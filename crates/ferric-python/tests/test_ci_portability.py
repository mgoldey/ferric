"""Source rules for what only macOS or Windows would refuse.

platform-tests.yml runs nightly, not on pull requests, so these rules hold the
patterns that have broken those systems before (each names the commit that
fixed it). A rule reads source text and each has the old, broken form as a test
case. What compiles only on Linux is scripts/check-other-platforms.sh's job, and
Windows' rules for open files are emulated by conftest.py.
Extension-free (conftest.EXTENSION_FREE).
"""

import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
WORKFLOWS = ("platform-tests.yml", "wheels-macwin.yml", "native-deps-macwin.yml")


def read(path):
    return path.read_text(encoding="utf-8")


def uncommented(text, mark):
    return "\n".join(
        "" if line.lstrip().startswith(mark) else line for line in text.splitlines()
    )


# --- the C++ shim: getenv ----------------------------------------------------


def stale_getenv(source):
    """Calls of the C runtime's getenv outside `ferric_getenv`. On Windows it
    reads a copy of the environment made at process start, so a variable set
    from Rust or Python was ignored (fa9f5486b)."""
    body = re.sub(
        r"static const char \*ferric_getenv\(.*?\n}\n", "", source, flags=re.S
    )
    return re.findall(r"(?<![\w])getenv\s*\(.*", uncommented(body, "//"))


def test_the_shim_reads_the_live_environment():
    shims = sorted((REPO / "crates/ferric-integrals/shim").glob("*.cc"))
    assert any("ferric_getenv(" in read(p) for p in shims)
    for p in shims:
        assert stale_getenv(read(p)) == [], p.name


def test_a_plain_getenv_is_found():
    old = 'const char *v = std::getenv("FERRIC_SHELLPAIR_CACHE");\n'
    assert stale_getenv(old)
    assert not stale_getenv(old.replace("std::getenv", "ferric_getenv"))


# --- Rust: flushing a read-only handle ---------------------------------------


def readonly_syncs(source):
    """`File::open(..)` followed by `sync_all`/`sync_data` in one statement and
    not in a `#[cfg(unix)]` function. Windows refuses to flush a read-only
    handle and to open a directory; every checkpoint write failed (fa9f5486b)."""
    code = uncommented(source, "//")
    found = []
    for m in re.finditer(r"File::open\([^;]*?\.sync_(?:all|data)\(\)", code):
        head = code[: m.start()]
        attributes = head[: head.rfind("fn ")].rsplit("}", 1)[-1]
        if "#[cfg(unix)]" not in attributes:
            found.append(m.group(0))
    return found


def test_no_read_only_handle_is_flushed_off_unix():
    for p in sorted((REPO / "crates").glob("*/src/**/*.rs")):
        assert readonly_syncs(read(p)) == [], p


def test_a_directory_sync_without_a_gate_is_found():
    old = (
        "fn a() {}\n"
        "fn sync_parent(path: &Path) -> Result<(), E> {\n"
        "    File::open(parent_dir(path))\n"
        "        .and_then(|dir| dir.sync_all())\n"
        "}\n"
    )
    assert readonly_syncs(old)
    assert not readonly_syncs(old.replace("fn sync_p", "#[cfg(unix)]\nfn sync_p"))


# --- shell: macOS has bash 3.2 -----------------------------------------------

BASH4 = {
    "sourcing a process substitution reads nothing (4a4c5bc25)": (
        r"(?:^|[;&|]\s*|\s)(?:\.|source)\s+<\("
    ),
    "a named file descriptor needs bash 4.1 (753f51193)": r"\{[A-Za-z_]\w*\}[<>]",
    "mapfile needs bash 4": r"\b(?:mapfile|readarray)\b",
    "associative arrays need bash 4": r"\b(?:declare|local|typeset)\s+-\w*A",
    "case conversion needs bash 4": r"\$\{\w+(?:\[[^]]*\])?(?:,,|\^\^)",
}


def bash4_only(source):
    code = uncommented(source, "#")
    return [why for why, pat in BASH4.items() if re.search(pat, code, re.M)]


def test_scripts_that_run_on_macos_stay_within_bash_3():
    text = "".join(
        uncommented(read(REPO / ".github/workflows" / w), "#") for w in WORKFLOWS
    )
    named = {REPO / s for s in re.findall(r"scripts/[\w./-]+\.sh", text)}
    # `build-${{ matrix.part }}.sh`
    named |= set((REPO / "scripts/wheels").glob("build-*.sh"))
    assert len(named) >= 5
    for p in sorted(named):
        assert bash4_only(read(p)) == [], p.name


@pytest.mark.parametrize(
    "old",
    [
        '. <(grep -E "^[A-Z]" scripts/wheels/native-pins.env)',
        "exec {GATE_OUT_FD}>&1",
        "mapfile -t BINS < list",
    ],
)
def test_bash_4_syntax_is_found(old):
    assert len(bash4_only(f"set -e\n{old}\n")) == 1
    assert not bash4_only(f'# {old}\n"$X" > "${{OUT}}" 2>&1\n')


# --- Python tests ------------------------------------------------------------

POSIX_SIGNALS = {"SIGHUP", "SIGKILL", "SIGQUIT", "SIGUSR1", "SIGUSR2", "SIGALRM"}


def import_time_signals(source):
    """`signal.SIGHUP` and the like, evaluated when the module is imported
    (decorators included). Windows has no such attribute, and pytest then
    collects NOTHING of the whole run (5d6f7fadf)."""

    def walk(node):
        if isinstance(node, ast.Attribute) and node.attr in POSIX_SIGNALS:
            if ast.unparse(node.value) == "signal":
                yield node.attr
        inside = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        for name, value in ast.iter_fields(node):
            if inside and name == "body":
                continue
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.AST):
                    yield from walk(child)

    return list(walk(ast.parse(source)))


def ungated_proc(source):
    """Reads /proc with no skip by platform anywhere in the file (4f004ada8).
    A skip without `flock` counts: only Linux has that command."""
    reads = any(
        isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and re.match(r"/proc/", n.value)
        for n in ast.walk(ast.parse(source))
    )
    gate = r"sys\.platform|platform\.system|which\(\"flock\"\)"
    return reads and not re.search(gate, source)


def python_tests():
    files = sorted(Path(__file__).parent.glob("*.py"))
    assert len(files) > 200
    return [p for p in files if p != Path(__file__)]


def test_python_tests_import_on_windows():
    assert {p.name for p in python_tests() if import_time_signals(read(p))} == set()


def test_python_tests_that_read_proc_are_gated():
    assert {p.name for p in python_tests() if ungated_proc(read(p))} == set()


def test_the_old_forms_are_found():
    old = (
        '@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])\n'
        "def test_a(sig):\n    os.kill(1, signal.SIGKILL)\n"
    )
    assert import_time_signals(old) == ["SIGHUP"]
    old = 'def test_a():\n    open("/proc/self/status").read()\n'
    assert ungated_proc(old)
    gate = '@pytest.mark.skipif(sys.platform != "linux", reason="r")\n'
    assert not ungated_proc(gate + old)
