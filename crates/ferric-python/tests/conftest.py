"""Shared fixtures and import guard for the ferric Python binding tests.

IMPORT MECHANISM. `ferric` is a compiled pyo3 extension. There is no pure-Python
fallback, so if the extension is not importable there is nothing to test. Rather
than letting every test in the suite blow up with an opaque ImportError, this
module turns a failed import into a single collection-time skip carrying the
exact command needed to fix it.

The extension reaches site-packages as a *symlink* to `target/release/libferric.so`
(see CLAUDE.md, "Python .so symlink -> target/release"), NOT as a maturin-copied
artifact. The practical consequence is that `cargo build --release -p ferric-python`
is sufficient to pick up binding changes -- no reinstall step -- but equally that
a stale or absent `target/release/libferric.so` silently serves old bindings.
"""

import errno
import math
import os
import shutil
import sys
from pathlib import Path

import pytest

# The terf/terfc methods read their tables from this directory unless the caller
# names another. Set here, before any test module is imported, so that no test's
# tables depend on which files were collected before it.
if not os.environ.get("FERRIC_TERF_TABLE_DIR"):
    os.environ["FERRIC_TERF_TABLE_DIR"] = str(
        Path(__file__).resolve().parents[3] / "terf-tables"
    )

_IMPORT_HINT = """\
ferric (the compiled pyo3 extension) is not importable.

Build it, then re-run:

    cargo build --release -p ferric-python

The extension is exposed to Python as a symlink from site-packages to
target/release/libferric.so, so a successful release build is normally all
that is required. If the symlink itself is missing, reinstall with:

    uv run maturin develop --release

Original error: {err}"""

try:
    import ferric
except Exception as _e:  # pragma: no cover - exercised only on a broken build
    ferric = None
    _IMPORT_ERROR = _IMPORT_HINT.format(err=_e)
else:
    _IMPORT_ERROR = None


# Test modules that never touch the extension: the derivation-proof runners
# and the registry test run plain sympy/numpy scripts, so they are collected
# even without a build. So are the tests of CI's own scripts, which ci.yml's
# `ci-scripts` job runs on a runner with no build. A missing extension must not turn them into a pass
# that ran nothing.
EXTENSION_FREE = frozenset(
    {
        "test_derivation_registry.py",
        "test_book_build.py",
        "test_pyi_covers_every_binding.py",
        "test_exception_sites_are_typed.py",
        "test_too_many_arguments_ratchet.py",
        "test_python_does_not_import_above.py",
        "test_docs_qmmm_page_is_current.py",
        "test_select_proofs.py",
        "test_shared_workflows.py",
        "test_ci_apt_install.py",
        "test_ci_blas_coretype.py",
        "test_ci_changes.py",
        "test_ci_examples.py",
        "test_ci_gate_clears_the_lock_before_every_stage.py",
        "test_ci_gate_clippy_scope.py",
        "test_ci_gate_test_scope.py",
        "test_ci_gate_timeout_starts_after_the_lock.py",
        "test_ci_portability.py",
        "test_ci_platform_due.py",
        "test_ci_pytest_shards.py",
        "test_ci_shard_weights.py",
        "test_ci_test_scope.py",
        "test_release_notes.py",
        "test_stack_doc.py",
        "test_derivation_scripts.py",
        "test_oomp2_mp3_identities_sympy.py",
        "test_ump3_spin_blocks_sympy.py",
        "test_opmp3_identities_sympy.py",
        "test_opmp3_closed_shell_sympy.py",
        "test_local_opmp3_proto.py",
        "test_local_opmp3_sympy.py",
        "test_terf_tables_package.py",
    }
)


def pytest_ignore_collect(collection_path, config):
    """Skip the whole suite with one informative message if the build is missing.

    This must be `pytest_ignore_collect` rather than the more obvious
    `pytest_collection_modifyitems`: the test modules do `import ferric` at
    module scope, so a missing extension raises during COLLECTION, before any
    item exists to attach a skip marker to. Handled at the wrong hook, the
    suite reports a collection ERROR (exit code 2, no message about how to fix
    it) instead of a clean skip.
    """
    if _IMPORT_ERROR is None:
        return None
    if collection_path.suffix == ".py" and collection_path.name.startswith("test_"):
        if collection_path.name in EXTENSION_FREE:
            return None
        print(f"\nSKIPPING {collection_path.name}:\n{_IMPORT_ERROR}\n")
        return True
    return None


def pytest_runtest_logstart(nodeid):
    """Leave the running test's name for scripts/ci-pytest-shard.sh, which
    prints it when a signal kills pytest."""
    if path := os.environ.get("FERRIC_LAST_TEST_FILE"):
        Path(path).write_text(nodeid, encoding="utf-8")


def pytest_runtest_setup(item):
    """`@pytest.mark.needs_terf`: fail, never skip, without the tables. Every
    checkout has them (`terf-tables/`), so a missing one is an error."""
    if item.get_closest_marker("needs_terf") is None:
        return
    tables = os.environ.get("FERRIC_TERF_TABLE_DIR", "")
    if not (Path(tables) / "16_4_2.bin").is_file():
        pytest.fail(
            f"no terfc table 16_4_2.bin in FERRIC_TERF_TABLE_DIR={tables!r}. The "
            "tables are committed: unset the variable to use the checkout's, and "
            "restore missing files with `git checkout -- terf-tables`"
        )


# ── Windows' rules for open files, on Linux ──


def git_bash(platform=sys.platform, which=shutil.which):
    """The bash that CI's scripts run in, to put first in a `subprocess` list.

    Windows looks in System32 before PATH, so a plain "bash" there is the WSL
    launcher, which fails when no distribution is installed. CI's own steps use
    the bash that comes with Git, so take that one, found from `git` itself.
    """
    if platform != "win32":
        return "bash"
    git = which("git")
    # Git/cmd/git.exe, Git/bin/git.exe or, inside Git's bash, Git/mingw64/bin/git.exe
    for root in Path(git).parents[1:3] if git else ():
        if (root / "bin" / "bash.exe").is_file():
            return str(root / "bin" / "bash.exe")
    pytest.fail("no bash of a Git for Windows installation beside `git`")


def _in_use(path):
    """Whether this process has `path` open or mapped."""
    path = os.path.realpath(path)
    for fd in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{fd}") == path:
                return True
        except OSError:  # the descriptor listdir itself used
            continue
    maps = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    return any(ln.partition("/")[2] == path[1:] for ln in maps.splitlines())


@pytest.fixture(autouse=sys.platform == "linux")
def windows_file_rules(monkeypatch):
    """Refuse from Python what Windows refuses: `os.fsync` of a read-only
    descriptor (EBADF), and `os.replace`/`os.rename` from or onto a file that is
    still open or mapped (WinError 32). `ferric.mo.stream_ov` did both, and only
    the Windows job saw it. Rust's own file calls are not covered."""
    import fcntl  # not on Windows

    fsync = os.fsync

    def checked_fsync(fd):
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        if flags & os.O_ACCMODE == os.O_RDONLY:
            raise OSError(errno.EBADF, "Windows: fsync of a read-only descriptor")
        return fsync(fd)

    def checked(move):
        def moved(src, dst, **kw):
            for p in (src, dst):
                if _in_use(p):
                    raise PermissionError(errno.EACCES, "Windows: file in use", str(p))
            return move(src, dst, **kw)

        return moved

    monkeypatch.setattr(os, "fsync", checked_fsync)
    monkeypatch.setattr(os, "replace", checked(os.replace))
    monkeypatch.setattr(os, "rename", checked(os.rename))


# ── Physical constants, duplicated deliberately ──
#
# These mirror ferric's own values. They are written out as literals rather
# than read back from the module under test on purpose: a test that sources its
# expected value from the code it is testing cannot detect a change to that
# value. Test 'constants_match_module' asserts the two agree, which is the
# check that actually has teeth.

# ferric_core::mol's Angstrom->Bohr factor is 1/0.529_177_210_92.
BOHR_PER_ANGSTROM = 1.0 / 0.529_177_210_92

# ferric_core::conformers::BOLTZMANN_HARTREE_PER_K
KB_HARTREE_PER_K = 3.166_811_563_455_608e-6

# ferric_core::conformers::DEFAULT_TEMPERATURE_K (thermochemical standard)
DEFAULT_T = 298.15

KT_AT_DEFAULT_T = KB_HARTREE_PER_K * DEFAULT_T


# Water, in Angstrom -- the geometry used throughout. Small enough that every
# SCF in this suite is sub-second at STO-3G.
WATER_ANGSTROM = [
    [0.0000, 0.0000, 0.0000],
    [0.0000, 0.0000, 0.9578],
    [0.9266, 0.0000, -0.2400],
]
WATER_SYMBOLS = ["O", "H", "H"]


def water_xyz_string():
    """The same water geometry as an XYZ string, for parse_xyz cross-checks.

    Written with the identical decimal literals as WATER_ANGSTROM so that any
    difference between the two paths is attributable to the code, not to the
    input.
    """
    rows = "\n".join(
        f"{s} {r[0]!r} {r[1]!r} {r[2]!r}" for s, r in zip(WATER_SYMBOLS, WATER_ANGSTROM)
    )
    return f"{len(WATER_SYMBOLS)}\n\n{rows}\n"


@pytest.fixture
def water_ensemble():
    """A one-conformer water ensemble."""
    return ferric.ConformerEnsemble.from_coordinates([WATER_ANGSTROM], WATER_SYMBOLS)


@pytest.fixture
def sto3g():
    return ferric.BasisSet.bundled("sto-3g")


def nuclear_repulsion_from_bohr(coords_bohr, charges):
    """Independent NRE from explicit Bohr coordinates.

    Deliberately reimplemented in Python: comparing ferric's NRE against
    ferric's own coordinates via ferric's own formula would be circular. This
    is the outside check that the stored numbers really are Bohr.
    """
    total = 0.0
    n = len(charges)
    for i in range(n):
        for j in range(i + 1, n):
            d = math.dist(coords_bohr[i], coords_bohr[j])
            total += charges[i] * charges[j] / d
    return total
