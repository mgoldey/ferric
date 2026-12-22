"""Calculations running at once in several Python threads of one process finish,
with the energy of a run alone.

The failure guarded against is a hang (or a crash) in OpenBLAS's worker pool,
so each case runs in a subprocess with a timeout."""

import os
import subprocess
import sys

import pytest

MOLECULES = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "testdata", "molecules"
)

SCRIPT = """
import sys
from concurrent.futures import ThreadPoolExecutor

import ferric

mol = ferric.Molecule.from_xyz(sys.argv[1])
basis = ferric.BasisSet.bundled("sto-3g")
aux = ferric.BasisSet.bundled("cc-pvdz-rifit")


def energy(_):
    return ferric.run_rimp2(mol, basis, aux).total_energy


alone = energy(0)
with ThreadPoolExecutor(2) as pool:
    together = list(pool.map(energy, range(6)))
worst = max(abs(e - alone) for e in together)
assert worst < 1e-9, (alone, together)
print("finished", len(together))
"""


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"OPENBLAS_NUM_THREADS": "1"},
        {"OPENBLAS_NUM_THREADS": "2"},
        {"FERRIC_BLAS_THREADS": "1"},
    ],
    ids=lambda s: ",".join(f"{k}={v}" for k, v in s.items()) or "defaults",
)
def test_two_calculations_at_once_finish(settings):
    # The thread settings of the test run itself must not decide the case.
    ours = ("OPENBLAS_NUM_THREADS", "FERRIC_BLAS_THREADS", "OPENBLAS_THREAD_TIMEOUT")
    env = {k: v for k, v in os.environ.items() if k not in ours}
    env.update({"RAYON_NUM_THREADS": "4"}, **settings)
    # subprocess.run kills the child when the timeout expires.
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, os.path.join(MOLECULES, "benzene.xyz")],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "finished 6" in done.stdout
