"""Give a forced OpenBLAS kernel to the system's OpenBLAS and to no other.

Python imports this at every start once ci-blas-coretype.sh (which says why) has
put its directory on PYTHONPATH. An OpenBLAS reads OPENBLAS_CORETYPE once, when it
is loaded: the system's is loaded here, with the variable set. ferric links it
and gets this copy; NumPy and SciPy load their own later, without the variable.

A program that Python starts loads the system's library anew, so it gets the
variable again: ferric-cli, a compiled test, mpirun. Python itself does not. If
one runs further down, this file clears the variable there, so a child whose
environment does not lead here does not get it either.
"""

import contextlib
import ctypes
import os
import subprocess
from pathlib import Path

VAR = "OPENBLAS_CORETYPE"


def child_env(program, env, core):
    """The environment for a child that was to be started with `env`."""
    env = os.environ if env is None else env
    leads_here = str(Path(__file__).parent) in env.get("PYTHONPATH", "").split(
        os.pathsep
    )
    if Path(program).name.startswith("python") or not leads_here or VAR in env:
        return env
    return {**env, VAR: core}


def for_children(core):
    start = subprocess.Popen.__init__

    def init(self, args, *rest, **kw):
        if len(rest) < 10:  # no positional env
            first = args if isinstance(args, (str, bytes, os.PathLike)) else args[0]
            program = os.fsdecode(kw.get("executable") or first)
            kw["env"] = child_env(program, kw.get("env"), core)
        start(self, args, *rest, **kw)

    subprocess.Popen.__init__ = init


if core := os.environ.get("FERRIC_CI_SYSTEM_CORETYPE"):
    os.environ[VAR] = core
    with contextlib.suppress(OSError):  # no such library: nothing to give it to
        ctypes.CDLL("libopenblas.so.0")
    del os.environ[VAR]
    for_children(core)
