"""Give a forced OpenBLAS kernel to the system's OpenBLAS and to no other.

Python imports this at every start once ci-blas-coretype.sh (which says why) has
put its directory on PYTHONPATH. An OpenBLAS reads OPENBLAS_CORETYPE once, when it
is loaded: the system's is loaded here, with the variable set. ferric links it
and gets this copy; NumPy and SciPy load their own later, without the variable.
"""

import contextlib
import ctypes
import os

if core := os.environ.get("FERRIC_CI_SYSTEM_CORETYPE"):
    os.environ["OPENBLAS_CORETYPE"] = core
    with contextlib.suppress(OSError):  # no such library: nothing to give it to
        ctypes.CDLL("libopenblas.so.0")
    del os.environ["OPENBLAS_CORETYPE"]
