"""The MPI world of a ferric script: rank, size, and the few collectives a
method-development script needs.

Run SPMD, one Python process per rank::

    mpirun -np 4 python script.py

Every rank runs the whole script. ``world()`` says which rank this is; the
collectives (``allreduce_sum``, ``bcast``, ``barrier``) must be called by
every rank, in the same order. Print and write files on the root only::

    w = ferric.parallel.world()
    if w.is_root:
        print(energy)

Without MPI (the default ``pip install ferric`` wheel, or one process) the
world is rank 0 of size 1 and every collective is a no-op, so the same script
runs serially, byte for byte. The MPI build is the ``ferric-mpi`` wheel, or a
source build with ``maturin develop --features mpi``; ``world().mpi_enabled``
says which one you have.

Interop with mpi4py
-------------------
There is one MPI per process, initialized once. ``world()`` initializes it
(MPI_THREAD_SERIALIZED) if nothing has, and mpi4py then finds it already
initialized and uses the same ``COMM_WORLD``. The rule: **import
``ferric.parallel`` (and call ``world()``) before ``mpi4py.MPI``.** mpi4py
imported first would initialize MPI itself, ferric would find MPI started
behind its back and report a one-rank world, and every rank would compute
alone; ``world()`` detects that and raises. mpi4py must link the same MPI
library as the ferric wheel.

ferric finalizes MPI at interpreter exit if it initialized it, except after
an uncaught exception or a nonzero ``sys.exit``: a failed rank exits without
finalizing, so ``mpirun`` tears the job down instead of leaving the other
ranks waiting in a collective. (A bare ``raise SystemExit(1)`` is not seen:
Python gives exit handlers no way to tell it from a clean exit; use
``sys.exit(1)``.)

Threads: the collectives may be called from any Python thread, one at a time
(ferric holds a lock around each); the first ``world()`` call must come from
the main thread, because MPI is finalized on the thread that initialized it.
"""

from __future__ import annotations

import atexit
import sys

from . import ferric as _ext

__all__ = ["World", "world"]

World = _ext.MpiWorld

_state = {"world": None, "failed": False}


def _excepthook(kind, value, tb):
    _state["failed"] = True
    _previous(kind, value, tb)


_previous = sys.excepthook
sys.excepthook = _excepthook


def _failed_exit(code) -> bool:
    """Whether ``sys.exit(code)`` reports failure (anything but None or 0)."""
    return code is not None and code != 0


_sys_exit = sys.exit


def _exit(status=None):
    # SystemExit does not pass through sys.excepthook, so a rank that exits
    # nonzero would otherwise run the atexit finalizer: MPI_Finalize waits for
    # every rank, and the ones still in a collective never arrive.
    if _failed_exit(status):
        _state["failed"] = True
    _sys_exit(status)


sys.exit = _exit


def _finalize() -> None:
    if not _state["failed"]:
        _ext._parallel_finalize()


def world() -> World:
    """The MPI world of this process (cached): ``rank``, ``size``,
    ``is_root``, ``allreduce_sum``, ``bcast``, ``barrier``, ``all_true``,
    ``aux_band``. ``barrier`` and ``all_true`` are tagged votes: one rank in
    each raises ``ComputationError`` on every rank (a mis-paired collective)."""
    w = _state["world"]
    if w is not None:
        return w
    w = _ext._parallel_world()
    mpi = sys.modules.get("mpi4py.MPI")
    if mpi is not None and w.size == 1 and mpi.COMM_WORLD.Get_size() > 1:
        raise RuntimeError(
            "mpi4py initialized MPI before ferric did (it is imported already), so "
            "ferric sees a one-rank world and each rank would compute alone: import "
            "ferric.parallel and call world() before importing mpi4py.MPI"
        )
    _state["world"] = w
    if w.mpi_enabled:
        atexit.register(_finalize)
    return w
