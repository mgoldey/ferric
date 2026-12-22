#!/usr/bin/env python3
"""Time RHF/cc-pVDZ on one alkane with a forced four-centre route.

For calibrating `ferric_core::memory::NOMINAL_BUDGET_BYTES`: the budget below
which `[scf] eri = "auto"` leaves the in-core store. Prints the wall time of
each repeat, the minimum, the total energy and the peak resident memory. Run it
on an idle machine.

    python scripts/time_nominal_budget.py --carbons 10 --eri incore \\
        --ferric target/release/ferric --repeat 3
"""

import argparse
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT = """[molecule]
xyz = "{xyz}"

[basis]
name = "cc-pvdz"

[method]
kind = "rhf"

[scf]
eri = "{eri}"

[memory]
budget_gb = {budget}
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--carbons", type=int, required=True)
    ap.add_argument("--eri", choices=["auto", "incore", "direct"], required=True)
    ap.add_argument("--ferric", type=Path, required=True)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--budget-gb", type=float, default=40.0)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    xyz = ROOT / f"testdata/molecules/alkane_{a.carbons}.xyz"
    if not xyz.is_file():
        print(f"no geometry {xyz}", file=sys.stderr)
        return 1
    env = {**os.environ, "RAYON_NUM_THREADS": str(a.threads)}
    walls = []
    with tempfile.TemporaryDirectory() as d:
        toml = Path(d) / "run.toml"
        toml.write_text(INPUT.format(xyz=xyz, eri=a.eri, budget=a.budget_gb))
        for _ in range(a.repeat):
            t = time.perf_counter()
            r = subprocess.run(
                [a.ferric.resolve(), toml], env=env, capture_output=True, text=True
            )
            walls.append(time.perf_counter() - t)
            if r.returncode:
                sys.stderr.write(r.stderr)
                return r.returncode
            energy = [x for x in r.stdout.splitlines() if re.search(r"energy", x, re.I)]
            print(f"{walls[-1]:9.2f} s  {energy[-1].strip() if energy else ''}")
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    print(
        f"C{a.carbons} eri={a.eri}: min {min(walls):.2f} s of {a.repeat}, "
        f"peak {peak:.2f} GiB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
