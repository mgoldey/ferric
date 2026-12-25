"""CI steps that run NumPy drop a forced Haswell kernel where it crashes.

PR 844's python-shard died with SIGSEGV in ``numpy.linalg.eigh`` on EPYC 9V74
and 9V45 hosts, without ferric loaded, because ci.yml's OPENBLAS_CORETYPE also
reaches NumPy's own OpenBLAS. scripts/ci-blas-coretype.sh says why and where the
variable is unset. Extension-free (conftest.EXTENSION_FREE).
"""

import re
import shlex
import subprocess
import sys
from pathlib import Path

import conftest
import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "ci-blas-coretype.sh"
WORKFLOWS = REPO / ".github" / "workflows"


def _choice(tmp_path, cpuinfo, before="export OPENBLAS_CORETYPE=Haswell", after=":"):
    """(what a child process sees, what the script printed)."""
    info = tmp_path / "cpuinfo"
    if cpuinfo is not None:
        vendor, model, flags = cpuinfo
        info.write_text(
            f"processor\t: 0\nvendor_id\t: {vendor}\nmodel name\t: {model}\n"
            f"flags\t\t: fpu avx2 {flags}\n\nprocessor\t: 1\n",
            newline="\n",
        )
    # As the steps run it: a child must see the variable gone, not empty.
    code = (
        f'set -euo pipefail; {before}; export CPUINFO="{info.as_posix()}"\n'
        f'source "{SCRIPT.as_posix()}"\n{after}\n'
        "bash -c 'echo \"child=${OPENBLAS_CORETYPE-absent}\"'"
    )
    run = subprocess.run(
        [conftest.git_bash(), "-c", code], capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    printed, child = run.stdout.strip().rsplit("\n", 1)
    return child.removeprefix("child="), printed


@pytest.mark.parametrize(
    ("cpuinfo", "seen"),
    [
        (("AuthenticAMD", "AMD EPYC 9V74 80-Core", "avx512f avx512_bf16"), "absent"),
        (("AuthenticAMD", "AMD EPYC 7763 64-Core", "sha_ni"), "Haswell"),
        (("GenuineIntel", "INTEL XEON 8573C", "avx512f avx512_bf16"), "Haswell"),
    ],
)
def test_only_amd_with_avx512_loses_the_forced_kernel(tmp_path, cpuinfo, seen):
    child, printed = _choice(tmp_path, cpuinfo)
    assert child == seen
    shown = "unset" if seen == "absent" else seen
    assert printed.startswith(f"CPU: {cpuinfo[1]}; OPENBLAS_CORETYPE={shown},")


@pytest.mark.skipif(sys.platform == "win32", reason="only Ubuntu's OpenBLAS needs it")
def test_the_system_library_alone_still_gets_the_variable(tmp_path):
    """Zen 5 needs it there. A fake ctypes shows what a library would read when
    Python starts, and in a Python started by that one."""
    (tmp_path / "ctypes.py").write_text(
        "import os\ndef CDLL(name): print(name, os.environ.get('OPENBLAS_CORETYPE'))\n"
    )
    child = "import os; print('later', os.environ.get('OPENBLAS_CORETYPE'))"
    parent = (
        f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
    )
    before = (
        "export OPENBLAS_CORETYPE=Haswell PYTHONUNBUFFERED=1 "
        f'PYTHONPATH="{tmp_path.as_posix()}"'
    )
    amd = ("AuthenticAMD", "AMD EPYC 9V45", "avx512f")
    after = shlex.join([Path(sys.executable).as_posix(), "-c", parent])
    _, printed = _choice(tmp_path, amd, before=before, after=after)
    assert printed.splitlines()[1:] == [
        "libopenblas.so.0 Haswell",
        "libopenblas.so.0 Haswell",
        "later None",
    ]


@pytest.mark.parametrize(("core", "status"), [("Cooperlake", 1), ("Haswell", 0)])
@pytest.mark.parametrize(
    "ferrics",
    [
        "/lib/x86_64-linux-gnu/libopenblas.so.0",
        "/v/lib/python3.12/site-packages/ferric.libs/libopenblas-1a.so.0",
    ],
)
def test_cooperlake_in_ferrics_library_fails_the_step(
    monkeypatch, capsys, ferrics, core, status
):
    monkeypatch.syspath_prepend(str(REPO / "scripts" / "ci-blas"))
    import cores

    site = "/v/lib/python3.12/site-packages"
    others = {
        f"{site}/numpy.libs/libscipy_openblas64_-4b.so": "Cooperlake",
        f"{site}/pyscf/lib/libopenblas-r0-f6.3.3.so": "Cooperlake",
    }
    monkeypatch.setattr(cores, "loaded", lambda: {ferrics: core, **others})
    monkeypatch.setattr(cores.importlib, "import_module", lambda name: None)
    monkeypatch.setattr(cores, "of_cli", lambda: None)
    assert cores.main() == status
    assert ("::error::" in capsys.readouterr().out) == bool(status)


# What a program without the variable runs on Zen 5 with OpenBLAS 0.3.20, and how
# OpenBLAS says so.
FAKE_CLI = """#!/bin/bash
echo "Core: ${OPENBLAS_CORETYPE:-Barcelona}" >&2
"""


@pytest.fixture
def zen5(tmp_path):
    """Run Python code as a step does on Zen 5, with a stand-in for ferric-cli."""
    (tmp_path / "ctypes.py").write_text("def CDLL(name): pass\n")
    cli = tmp_path / "ferric-cli"
    cli.write_text(FAKE_CLI)
    cli.chmod(0o755)
    before = (
        f'export OPENBLAS_CORETYPE=Haswell FERRIC_CLI="{cli.as_posix()}" '
        f'PYTHONPATH="{tmp_path.as_posix()}"'
    )

    def run(code):
        after = shlex.join([Path(sys.executable).as_posix(), "-c", code]) + " 2>&1"
        amd = ("AuthenticAMD", "AMD EPYC 9V45", "avx512f")
        return _choice(tmp_path, amd, before=before, after=after)[1].splitlines()[1:]

    return run


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a bash script")
def test_programs_that_python_starts_get_the_variable(zen5):
    """Main's run of 2026-12-23 on EPYC 9V45: the extension ran Haswell kernels and
    ferric-cli Barcelona, and 14 tests that compare their bits failed."""
    code = """if True:
        import os, subprocess, sys
        cli = os.environ["FERRIC_CLI"]
        show = "import os; print('python', os.environ.get('OPENBLAS_CORETYPE'))"
        run = lambda *a, **kw: subprocess.run(a, check=True, **kw)
        run(cli)
        run(cli, env=dict(os.environ))
        run("bash", "-c", cli)
        subprocess.Popen([cli]).wait()
        # Never Python, not even one that skips sitecustomize or runs under bash.
        run(sys.executable, "-c", show)
        run(sys.executable, "-I", "-c", show)
        run("bash", "-c", f'{sys.executable} -c "{show}"')
        # Nor a child whose environment does not lead to sitecustomize.
        run("bash", "-c", "echo bare ${OPENBLAS_CORETYPE-None}", env={"PATH": os.environ["PATH"]})
        print("here", os.environ.get("OPENBLAS_CORETYPE"))
    """
    assert sorted(zen5(code)) == sorted(
        ["Core: Haswell"] * 4 + ["python None"] * 3 + ["bare None", "here None"]
    )


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a bash script")
@pytest.mark.parametrize(("core", "status"), [("Haswell", 0), ("Zen", 1)])
def test_a_cli_with_other_kernels_than_the_extension_fails_the_step(zen5, core, status):
    """cores.py asks ferric-cli itself, started as the tests start it."""
    scripts = (REPO / "scripts" / "ci-blas").as_posix()
    code = f"""if True:
        import sys, types
        sys.path.insert(0, {scripts!r})
        import cores
        cores.loaded = lambda: {{"/lib/libopenblas.so.0": {core!r}}}
        cores.importlib = types.SimpleNamespace(import_module=lambda name: None)
        print("status", cores.main())
    """
    out = zen5(code)
    assert out[1].startswith("Haswell ") and out[1].endswith("/ferric-cli")
    assert ("::error::" in "".join(out)) == bool(status)
    assert out[-1] == f"status {status}"


def test_nothing_is_set_where_nothing_was_set(tmp_path):
    """macOS has no /proc/cpuinfo, and its jobs do not set the variable."""
    child, _ = _choice(tmp_path, None, before="unset OPENBLAS_CORETYPE")
    assert child == "absent"


def _steps(workflow):
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    for job in re.split(r"^  (?=[\w-]+:$)", text.split("\njobs:\n")[1], flags=re.M):
        for step in job.split("\n      - ")[1:]:
            yield job.split(":")[0], step


# A step that starts pytest, the crosscode containers or the example scripts.
RUNS_NUMPY = re.compile(
    r"-m pytest|--no-sync pytest|make -C benchmarks/crosscode (?!ext)"
    r'|"\$\{run\[@\]\}" python'
)


@pytest.mark.parametrize(("workflow", "count"), [("ci.yml", 9), ("crosscode.yml", 2)])
def test_every_step_that_runs_numpy_sources_the_script(workflow, count):
    steps = [
        step
        for job, step in _steps(workflow)
        if RUNS_NUMPY.search(re.sub(r"^\s*#.*$", "", step, flags=re.M))
        and job != "ci-scripts"  # installs pytest alone
    ]
    assert len(steps) == count, [s.splitlines()[0] for s in steps]
    for step in steps:
        assert "source scripts/ci-blas-coretype.sh" in step, step.splitlines()[0]
    shard = (REPO / "scripts" / "ci-pytest-shard.sh").read_text(encoding="utf-8")
    assert shard.index('/ci-blas-coretype.sh" "$VPY" || exit 1') < shard.index(
        "-m pytest"
    )
