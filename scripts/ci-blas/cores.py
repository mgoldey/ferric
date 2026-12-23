"""Print the kernels each loaded OpenBLAS chose; fail if ferric's are wrong.

Run by ci-blas-coretype.sh. Ubuntu 22.04's OpenBLAS 0.3.20, which ferric links
in CI, multiplies matrices wrongly with its Cooperlake kernels (see ci.yml).
"""

import contextlib
import ctypes
import importlib
import re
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


def main() -> int:
    # A job may do without one; a broken ferric is for the steps that need it.
    for module in ("ferric", "numpy.linalg", "scipy.linalg"):
        with contextlib.suppress(ImportError):
            importlib.import_module(module)
    bad = 0
    for path, core in loaded().items():
        ours = not OTHERS.search(path)
        print(f"{core:12} {path}")
        if ours and core.lower() == "cooperlake":
            print(f"::error::ferric's OpenBLAS runs Cooperlake kernels: {path}")
            bad = 1
    return bad


if __name__ == "__main__":
    sys.exit(main())
