"""scripts/opmp3_closed_shell_sympy.py must hold, and must fail under each mutation.

The script proves that the closed-shell spin-adapted RI route of OP-MP3
(``ferric-mp2/src/opmp3_closed_shell.rs``) equals the spin-orbital MP3 and
OP-MP3 W matrices: the residual (alpha-beta and alpha-alpha blocks), W^(2)
and W^(3) split into same- and opposite-spin channels for both spins, and the
channel traces, as exact sympy polynomial identities. The unmutated run must
exit 0; each mutation must exit nonzero with its own identity red.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("sympy", reason="sympy is needed for the symbolic identities")

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "opmp3_closed_shell_sympy.py"


def _run(mutation):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OPMP3_CS_MUTATION=mutation)
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )


def test_identities_hold():
    r = _run("")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "all identities hold" in r.stdout
    assert "FAIL" not in r.stdout


@pytest.mark.parametrize(
    ("mutation", "failing", "holding"),
    [
        ("ring_no_swap", "C1 closed-shell residual", "C2 W^(2) SS alpha"),
        ("drop_exchange", "C3 W^(3) OS alpha", "C2 W^(2) OS alpha"),
        ("ss_unsymmetrized", "C2 W^(2) SS alpha", "C1 closed-shell residual"),
    ],
)
def test_each_mutation_turns_the_script_red(mutation, failing, holding):
    r = _run(mutation)
    assert r.returncode != 0, r.stdout
    lines = r.stdout.splitlines()
    assert any(ln.startswith("FAIL") and failing in ln for ln in lines), r.stdout
    assert any(ln.startswith("ok") and holding in ln for ln in lines), r.stdout
