"""The three method-development ports under ``mpirun``, at np = 1, 2 and 3.

``ferric.parallel`` is real only in an MPI build (``maturin develop --features
mpi``, the ``ferric-mpi`` wheel) and with an ``mpirun`` on PATH; otherwise
every test here skips, so the default suite stays green. The worker
(``mpi_ports_worker.py``) runs each port with the rank's band of the
auxiliary index and writes its numbers; this file launches it and requires,
against ``compute(None)`` (the same code, serial, whole factor):

* every rank got the same numbers, and the same as the serial run to 1e-10
  (energies and TDHF roots);
* the bands partition the auxiliary index: disjoint, ordered, covering naux,
  each rank holding only its rows;
* the exact-4-index RHF of water/STO-3G equals -74.9631468000 Ha at every
  rank count, through the default driver path and an explicit ``exact``
  J/K: at np = 2 DirectJK once gave +156.3238081949 Ha (converged=false).

Skipped when no MPI: ``ferric.parallel.world().mpi_enabled`` false, or no
``mpirun``. Launch flags: ``--oversubscribe``; running as root needs
``OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`` (set below).

HOW THIS FAILS IF BROKEN (each seen to fail): an all-reduce dropped from
``linear`` moves the CCD energy by ~1e-2 Ha at np >= 2; ``replicate`` dropped
from ``direct_terms`` leaves ranks with different Davidson states; the band
of ``stream_ov`` ignored makes ``scs_band`` the whole range at every rank.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ferric = pytest.importorskip("ferric")
from ferric import parallel as fparallel  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mpi_ports_worker as worker  # noqa: E402

MPIRUN = shutil.which("mpirun")
pytestmark = pytest.mark.skipif(
    MPIRUN is None or not fparallel.world().mpi_enabled,
    reason="needs an MPI build of ferric (--features mpi) and mpirun",
)

RHF_WATER_STO3G = -74.9631468000
BAR = 1e-10
NPS = (1, 2, 3)


@pytest.fixture(scope="module")
def serial():
    return worker.compute(None)


def _env() -> dict:
    return dict(
        os.environ,
        OMPI_ALLOW_RUN_AS_ROOT="1",
        OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
        OPENBLAS_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )


def _launch(np_: int, out_dir: Path) -> list[dict]:
    env = _env()
    cmd = [MPIRUN, "-np", str(np_), "--oversubscribe", sys.executable]
    cmd += [str(HERE / "mpi_ports_worker.py"), str(out_dir)]
    run = subprocess.run(
        cmd, env=env, capture_output=True, text=True, timeout=900, check=True
    )
    ranks = sorted(out_dir.glob("rank*.json"))
    assert len(ranks) == np_, f"np={np_}: {len(ranks)} rank files\n{run.stderr[-3000:]}"
    return [json.loads(p.read_text()) for p in ranks]


@pytest.fixture(scope="module", params=NPS)
def ranks(request, tmp_path_factory):
    return request.param, _launch(
        request.param, tmp_path_factory.mktemp(f"np{request.param}")
    )


def _flat(d: dict):
    for k, v in d.items():
        if isinstance(v, float):
            yield k, [v]
        elif isinstance(v, list) and v and isinstance(v[0], float):
            yield k, v


def test_every_rank_agrees_with_the_serial_run(ranks, serial):
    np_, results = ranks
    for r in results:
        assert r["size"] == np_
        for key, vals in _flat(serial):
            got = r[key] if isinstance(r[key], list) else [r[key]]
            assert len(got) == len(vals), key
            for a, b in zip(got, vals):
                assert abs(a - b) < BAR, (np_, r["rank"], key, a, b)


def test_ranks_agree_with_each_other(ranks):
    _, results = ranks
    for key in ("ccd", "lccd", "linlccd", "mp3_e3", "tdhf_singlet", "scs_os"):
        assert all(r[key] == results[0][key] for r in results), key


def test_bands_partition_the_auxiliary_index(ranks, serial):
    np_, results = ranks
    naux = serial["naux"]
    bands = [tuple(r["band"]) for r in results]
    assert bands[0][0] == 0 and bands[-1][1] == naux
    assert all(a[1] == b[0] for a, b in zip(bands, bands[1:])), bands
    widths = [b - a for a, b in bands]
    assert max(widths) - min(widths) <= 1
    for r, (p0, p1) in zip(results, bands):
        assert r["band_rows"] == [p1 - p0] * 3
        if np_ > 1:
            assert tuple(r["scs_band"]) == (p0, p1)


def test_exact_four_index_rhf_is_the_same_at_every_rank_count(ranks):
    np_, results = ranks
    for r in results:
        for key in ("rhf_sto3g_default", "rhf_sto3g_exact_jk"):
            assert abs(r[key] - RHF_WATER_STO3G) < 1e-9, (np_, key, r[key])


def _mpirun_code(np_: int, code: str, timeout: int):
    cmd = [MPIRUN, "-np", str(np_), "--oversubscribe", sys.executable, "-c", code]
    return subprocess.run(
        cmd, env=_env(), capture_output=True, text=True, timeout=timeout
    )


def test_concurrent_python_threads_enter_mpi_one_at_a_time():
    # Every thread issues the same collective (same op, same shape), so any
    # pairing of one rank's threads with the other's is a valid matching.
    code = """
import threading
import numpy as np
from ferric import parallel
w = parallel.world()
bad = []
def work():
    for _ in range(40):
        a = np.ones(64)
        w.allreduce_sum(a)
        if not (a == w.size).all():
            bad.append(a[0])
ts = [threading.Thread(target=work) for _ in range(6)]
[t.start() for t in ts]
[t.join() for t in ts]
assert not bad, bad[:3]
"""
    run = _mpirun_code(2, code, 300)
    assert run.returncode == 0, run.stderr[-2000:]


def test_world_cannot_be_first_initialized_on_a_worker_thread():
    code = """
import threading
from ferric import parallel
err = []
def work():
    try:
        parallel.world()
    except RuntimeError as e:
        err.append(str(e))
t = threading.Thread(target=work)
t.start()
t.join()
assert err and "main thread" in err[0], err
assert parallel.world().mpi_enabled
"""
    run = _mpirun_code(1, code, 120)
    assert run.returncode == 0, run.stderr[-2000:]


def test_barrier_paired_with_all_true_raises_on_every_rank():
    # Rank 0 in barrier, the others in all_true: a mis-paired collective.
    # Every rank must raise (never hang, never abort only some ranks), and
    # the ranks must still be in step for the next collective.
    code = """
import sys
from ferric import parallel, ComputationError
w = parallel.world()
try:
    if w.rank == 0:
        w.barrier()
    else:
        w.all_true(True)
    raised = ""
except ComputationError as e:
    raised = str(e)
print(f"rank {w.rank}: raised={'mis-paired rank collective' in raised}", flush=True)
assert "mis-paired rank collective" in raised, raised
w.barrier()
assert w.all_true(True) and not w.all_true(w.rank != 0)
"""
    run = _mpirun_code(3, code, 120)  # a hang is a TimeoutExpired failure
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    assert run.stdout.count("raised=True") == 3, run.stdout


def test_a_rank_that_exits_nonzero_does_not_hang_the_others():
    code = """
import sys
from ferric import parallel
w = parallel.world()
if w.rank == 1:
    sys.exit(3)
w.barrier()
"""
    run = _mpirun_code(2, code, 120)  # a hang is a TimeoutExpired failure
    assert run.returncode != 0


def test_distributed_drpa_is_the_serial_energy():
    # Each rank also runs the replicated serial energy, as its own reference.
    code = """
import ferric
from ferric import parallel
w = parallel.world()
mol = ferric.Molecule.from_xyz(WATER)
bases = [ferric.BasisSet.bundled(b) for b in ("cc-pvdz", "cc-pvdz-ri")]
kw = dict(frozen_core=1, n_quad=16, scf_energy_conv=1e-10, scf_density_conv=1e-8)
got = ferric.run_drpa_distributed(mol, *bases, **kw)
ref = ferric.run_pdep_rpa(mol, *bases, trunc_thresh=0.0, **kw)
assert abs(got["e_rpa"] - ref.e_rpa) < 1e-9, (got, ref.e_rpa)
assert got["ranks"] == w.size and got["distributed"] == (w.size > 1)
if w.size > 1:
    p0, p1 = got["aux_rows"]
    assert 0 < p1 - p0 < 84 and got["bytes_sent"] > 0, got
"""
    code = code.replace("WATER", repr(str(worker.WATER)))
    for np_ in NPS:
        run = _mpirun_code(np_, code, 600)
        assert run.returncode == 0, (np_, run.stderr[-2000:])
