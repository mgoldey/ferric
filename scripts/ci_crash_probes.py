#!/usr/bin/env python3
"""TEMPORARY: narrow down the SIGSEGV of python-shard (3/3) in numpy's eigh.

Remove this file and its ci.yml step when the crash is explained. Each probe is
a process of its own; its line is ``probe NAME: ok | exit N | signal S``. The
stacks follow after all lines, so that slow gdb runs cost no probe.

    python scripts/ci_crash_probes.py [NAME...]     (default: all, in order)
"""

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

BUDGET_S = 420  # of the whole step
PROBE_S = 60
START = time.monotonic()

EIGH = """
import numpy as np
def eigh(a):
    for _ in range(3):
        np.linalg.eigh(a)
rng = np.random.default_rng(0)
x = rng.standard_normal((576, 576))
eigh(x + x.T)
y = x[:, :300]          # rank 300 of 576, as the two-electron matrix is
eigh(y @ y.T)
"""
MAPS = """
import re
print(*sorted({m[0] for m in re.finditer(r"/\\S*(?:blas|gomp|lapack)\\S*",
                                         open("/proc/self/maps").read())}), sep="\\n")
"""
# What tests/test_blas_threads.py does to the BLAS libraries.
THREADS = """
import ctypes, ferric
for n in (1, 3, 4, 100000, None):
    ferric.set_blas_threads(n)
for path in {l.split()[-1] for l in open("/proc/self/maps")
             if "openblas" in l and "numpy" not in l and "scipy" not in l}:
    lib = ctypes.CDLL(path)
    before = lib.openblas_get_num_threads()
    lib.openblas_set_num_threads(100000)
    lib.openblas_set_num_threads(before)
"""
MATRIX = """
import sys
sys.path.insert(0, "examples/python")
import numpy as np, ferric, ccd_from_blocks
mol = ferric.Molecule.from_xyz(WATER)
bs = ferric.BasisSet.bundled("cc-pvdz")
c = ccd_from_blocks.reference(mol, bs).mo_coeff
g = ferric.AoIntegrals(mol, bs).ao2mo(c, c, c, c).reshape(c.shape[1] ** 2, -1)
a = 0.5 * (g + g.T)
np.save("probe-matrix.npy", a)
print(a.shape, a.dtype, "finite", np.isfinite(a).all(), "address % 64", a.ctypes.data % 64)
"""
TESTS = "crates/ferric-python/tests/"
FILE = TESTS + "test_python_method_ports.py"
TEST = FILE + "::test_integral_direct_and_exact_factor_routes_agree"
PYTEST = ["-m", "pytest", "-q", "-p", "no:cacheprovider"]


def after(module: str) -> list[str]:
    """The crashing test in a process that imported `module` first."""
    return [
        "-c",
        f"import {module}, pytest, sys; sys.exit(pytest.main({[*PYTEST[2:], TEST]}))",
    ]


UNSET = {"OPENBLAS_CORETYPE": None, "OPENBLAS_NUM_THREADS": None}
# name: (arguments of python, changes to the environment)
PROBES = {
    "numpy": (["-c", EIGH + MAPS], {}),
    "numpy, no CORETYPE": (["-c", EIGH], {"OPENBLAS_CORETYPE": None}),
    "numpy, no NUM_THREADS": (["-c", EIGH], {"OPENBLAS_NUM_THREADS": None}),
    "numpy, neither": (["-c", EIGH], UNSET),
    "ferric, numpy": (["-c", "import ferric" + EIGH + MAPS], {}),
    "ferric thread calls, numpy": (["-c", THREADS + EIGH], {}),
    "test": ([*PYTEST, TEST], {}),
    "file": ([*PYTEST, FILE], {}),
    "thread tests + file": ([*PYTEST, TESTS + "test_blas_threads.py", FILE], {}),
    "matrix from ferric": (["-c", MATRIX + MAPS], {}),
    "matrix, numpy only": (["-c", EIGH + 'eigh(np.load("probe-matrix.npy"))'], {}),
    "matrix, same process": (["-c", MATRIX + "np.linalg.eigh(a)"], {}),
    "pyscf, test": (after("pyscf"), {}),
    "rdkit, test": (after("rdkit.Chem.AllChem"), {}),
    "h5py, test": (after("h5py"), {}),
}  # fmt: skip
# Only by name: the check of this script itself.
SELFTEST = {
    "selftest crash": (["-c", EIGH + "import ctypes; ctypes.memset(8, 0, 64)"], {}),
    "selftest exit": (["-c", "raise SystemExit(3)"], {}),
    "selftest hang": (["-c", "import time; time.sleep(999)"], {}),
}

SELECT_FAULTED = """python
f = gdb.newest_frame()
while f and f.type() != gdb.SIGTRAMP_FRAME: f = f.older()
(f.older() if f else gdb.newest_frame()).select()"""


def left() -> float:
    return BUDGET_S - (time.monotonic() - START)


def run(name: str, args: list[str], env: dict) -> int | None:
    """Run one probe and print its line; the pid if a signal killed it."""
    if left() < 5:
        print(f"probe {name}: not run, no time left", flush=True)
        return None
    full = {**os.environ, "PYTHONFAULTHANDLER": "1", **env}
    full = {k: v for k, v in full.items() if v is not None}
    log = Path("probe.log")
    t0 = time.monotonic()
    with log.open("w") as out:
        p = subprocess.Popen([sys.executable, *args], env=full, stdout=out, stderr=out)
        try:
            rc = p.wait(min(PROBE_S, left()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            rc = None
    state = (
        "timeout"
        if rc is None
        else "ok"
        if rc == 0
        else f"signal {signal.Signals(-rc).name}"
        if rc < 0
        else f"exit {rc}"
    )
    print(f"probe {name}: {state} ({time.monotonic() - t0:.0f} s)", flush=True)
    text = log.read_text(errors="replace").splitlines()
    # The whole output of a success is short; a failure's end tells the cause.
    for line in text if rc == 0 else text[:12] + ["..."] + text[-12:]:
        print("   ", line[:200])
    return p.pid if rc is not None and rc < 0 else None


def stack(name: str, pid: int) -> None:
    core = Path(f"core.{pid}")
    if not core.exists():  # a system that pipes cores to systemd-coredump
        cmd = ["coredumpctl", "dump", str(pid), "-o", str(core)]
        subprocess.run(cmd, capture_output=True, check=False, timeout=30)
    print(f"=== stack of probe {name}", flush=True)
    cmd = ["gdb", "-batch", "-ex", "info sharedlibrary"]
    cmd += ["-ex", "thread apply all backtrace 14", "-ex", SELECT_FAULTED]
    cmd += ["-ex", "frame", "-ex", "x/6i $pc", "-ex", "info registers"]
    cmd += ["-ex", "info all-registers mxcsr k0 k1 ymm0 ymm1"]
    cmd += [os.path.realpath(sys.executable), str(core)]
    out = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=max(5, min(60, left())),
    )
    keep = re.compile(r"\.so|^#|^Thread|^=>|^ +0x|^r|^eflags|^mxcsr|^[ky]\w+ ")
    for line in (out.stdout + out.stderr).splitlines():
        if keep.search(line):
            print("   ", line[:220])
    core.unlink(missing_ok=True)


def main() -> int:
    os.chdir(Path(__file__).resolve().parents[1])
    water = next(Path().glob("**/molecules/water.xyz"))
    known = {**PROBES, **SELFTEST}
    names = sys.argv[1:] or list(PROBES)
    for cmd in (
        "ulimit -s",
        "grep -m1 'model name' /proc/cpuinfo",
        "grep -m1 flags /proc/cpuinfo",
    ):
        print(
            subprocess.run(
                ["bash", "-c", cmd], capture_output=True, text=True, check=False
            ).stdout
        )
    info = "import numpy; numpy.show_config()\ntry:\n import threadpoolctl as t; print(t.threadpool_info())\nexcept ImportError: print('no threadpoolctl')"
    subprocess.run([sys.executable, "-c", info], check=False, timeout=30)
    died = {}
    for name in names:
        args, env = known[name]
        args = [
            a.replace("WATER", repr(str(water))) if a.startswith("\nimport sys") else a
            for a in args
        ]
        if pid := run(name, args, env):
            died[name] = pid
    for name, pid in died.items():
        if left() < 10:
            print(f"no time left for the stack of probe {name}")
            continue
        try:
            stack(name, pid)
        except (OSError, subprocess.SubprocessError) as e:
            print(f"no stack of probe {name}: {e!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
