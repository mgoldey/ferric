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


def _launch(np_: int, out_dir: Path) -> list[dict]:
    env = dict(
        os.environ,
        OMPI_ALLOW_RUN_AS_ROOT="1",
        OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
        OPENBLAS_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    cmd = [MPIRUN, "-np", str(np_), "--oversubscribe", sys.executable]
    cmd += [str(HERE / "mpi_ports_worker.py"), str(out_dir)]
    run = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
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
