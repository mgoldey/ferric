"""scripts/mpi-hold-exit.sh: one rank's exit waits for the other ranks' commands."""

import os
import subprocess
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "mpi-hold-exit.sh"


def start(markers, rank, command, size=2, limit="30"):
    env = dict(
        os.environ,
        OMPI_COMM_WORLD_RANK=str(rank),
        OMPI_COMM_WORLD_SIZE=str(size),
        MPI_HOLD_EXIT_SECONDS=limit,
    )
    return subprocess.Popen([str(SCRIPT), str(markers), "sh", "-c", command], env=env)


def test_a_finished_rank_waits_for_the_others(tmp_path):
    first = start(tmp_path / "m", 0, "exit 0")
    time.sleep(0.5)
    assert first.poll() is None, "rank 0 left while rank 1 had not finished"
    second = start(tmp_path / "m", 1, "exit 0")
    assert first.wait(timeout=20) == 0
    assert second.wait(timeout=20) == 0


def test_the_command_status_is_kept(tmp_path):
    assert start(tmp_path / "m", 0, "exit 7", size=1).wait(timeout=20) == 7


def test_the_wait_is_bounded(tmp_path):
    assert start(tmp_path / "m", 0, "exit 0", limit="1").wait(timeout=20) == 0
