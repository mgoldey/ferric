"""Print the kernels each OpenBLAS chose; fail if ferric's are wrong.

Run by ci-blas-coretype.sh. Ubuntu 22.04's OpenBLAS 0.3.20, which ferric links
in CI, multiplies matrices wrongly with its Cooperlake kernels (see ci.yml). And
tests compare ferric-cli with the extension bit for bit: both need one kernel.
"""

import contextlib
import ctypes
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path


MAPS = Path("/proc/self/maps")  # Linux only
# Another wheel's copy: numpy's and scipy's in `<package>.libs`, PySCF's in
# `pyscf/lib`. Ferric's is in `ferric*.libs` or is the system's.
OTHERS = re.compile(r"/(?:site|dist)-packages/(?!ferric[^/]*\.libs/)")


def loaded() -> dict[str, str]:
    """Path of every OpenBLAS in this process -> the core it runs."""
    maps = MAPS.read_text(encoding="utf-8") if MAPS.exists() else ""
    cores = {}
    for path in sorted(set(re.findall(r"/\S*openblas\S*", maps))):
        lib = ctypes.CDLL(path)
        # The wheels of NumPy and SciPy rename the symbols of their copies.
        for before, after in ("", ""), ("scipy_", ""), ("scipy_", "64_"):
            if get := getattr(lib, f"{before}openblas_get_corename{after}", None):
                get.restype = ctypes.c_char_p
                cores[path] = get().decode()
    return cores


def of_cli() -> tuple[str, str] | None:
    """The ferric-cli that the tests start, and the core it runs."""
    default = Path(__file__).parents[2] / "target" / "release" / "ferric-cli"
    cli = os.environ.get("FERRIC_CLI") or str(default)
    if not Path(cli).is_file():
        return None
    # From level 2 on, OpenBLAS names its core on stderr when it is loaded.
    env = {**os.environ, "OPENBLAS_VERBOSE": "2"}
    run = subprocess.run([cli, "--version"], env=env, capture_output=True, text=True)
    core = re.search(r"^Core: (\S+)", run.stderr, flags=re.M)
    return (cli, core[1]) if core else None


def main() -> int:
    # A job may do without one; a broken ferric is for the steps that need it.
    for module in ("ferric", "numpy.linalg", "scipy.linalg"):
        with contextlib.suppress(ImportError):
            importlib.import_module(module)
    bad = 0
    ferrics = set()
    for path, core in loaded().items():
        ours = not OTHERS.search(path)
        print(f"{core:12} {path}")
        if ours:
            ferrics.add(core.lower())
        if ours and core.lower() == "cooperlake":
            print(f"::error::ferric's OpenBLAS runs Cooperlake kernels: {path}")
            bad = 1
    if cli := of_cli():
        path, core = cli
        print(f"{core:12} {path}")
        if ferrics and core.lower() not in ferrics:
            print(f"::error::{path} runs {core} kernels, the extension {ferrics}")
            bad = 1
    return bad


if __name__ == "__main__":
    sys.exit(main())
