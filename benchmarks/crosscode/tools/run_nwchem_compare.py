"""Run the exact-integral PBE0 comparison against NWChem, alternating codes.

usage: run_nwchem_compare.py INPUTS_DIR RESULTS_JSON [FERRIC_CASE] [ROUNDS]

FERRIC_CASE is "pbe0-exact" (ferric's defaults, the README result; the
default) or "pbe0-exact-link" (fused LinK, no DF pre-stage, set by hand).
For each water chain (H2O)16 and (H2O)32 it runs ROUNDS rounds (default 3),
each round ferric then NWChem, one process at a time, and records wall time
and final energy of every run; each run's output goes to logs/ beside
RESULTS_JSON. This is the protocol behind
results-nwchem-defaults.json and results-nwchem-rerun.json.

ferric: FERRIC_BIN (default "ferric"), RAYON_NUM_THREADS=4, no
OPENBLAS_NUM_THREADS or OMP_NUM_THREADS set. NWChem:
"mpirun -np 4 nwchem", 1 thread per rank (NWCHEM_CMD overrides the command).
WATER_NS (default "16,32") picks the chain lengths; inputs exist for 16 and 32.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

INP = Path(sys.argv[1]).resolve()
RES = Path(sys.argv[2])
FERRIC_CASE = sys.argv[3] if len(sys.argv) > 3 else "pbe0-exact"
ROUNDS = int(sys.argv[4]) if len(sys.argv) > 4 else 3
NS = tuple(int(x) for x in os.environ.get("WATER_NS", "16,32").split(","))
LOGS = RES.parent / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

FERRIC = os.environ.get("FERRIC_BIN", "ferric")
NWCHEM = os.environ.get(
    "NWCHEM_CMD", "mpirun --allow-run-as-root --oversubscribe -np 4 nwchem"
).split()

base_env = {
    k: v
    for k, v in os.environ.items()
    if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS")
}
ENERGY = {
    "ferric": re.compile(r"energy\s*=\s*(-?\d+\.\d+) Hartree"),
    "nwchem": re.compile(r"Total DFT energy =\s*(-?\d+\.\d+)"),
}


def job(code: str, n: int) -> tuple[list[str], Path, dict[str, str]]:
    if code == "ferric":
        cwd = INP / FERRIC_CASE / "ferric"
        return [FERRIC, f"w{n}.toml"], cwd, {"RAYON_NUM_THREADS": "4"}
    cwd = INP / "pbe0-exact" / "nwchem"
    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    return [*NWCHEM, f"w{n}.nw"], cwd, env


runs = []
for n in NS:
    for r in range(ROUNDS):
        for code in ("ferric", "nwchem"):
            cmd, cwd, extra = job(code, n)
            t0 = time.perf_counter()
            p = subprocess.run(
                cmd,
                cwd=cwd,
                env=dict(base_env, **extra),
                capture_output=True,
                text=True,
                check=False,
            )
            dt = time.perf_counter() - t0
            (LOGS / f"w{n}.{code}.r{r}.log").write_text(p.stdout + p.stderr)
            m = ENERGY[code].findall(p.stdout + p.stderr)
            row = {
                "n": n,
                "kind": code,
                "round": r,
                "rc": p.returncode,
                "seconds": round(dt, 2),
                "energy": float(m[-1]) if m else None,
            }
            print(json.dumps(row), flush=True)
            runs.append(row)

RES.write_text(json.dumps({"ferric_case": FERRIC_CASE, "runs": runs}, indent=1))
for n in NS:
    for code in ("ferric", "nwchem"):
        t = [x["seconds"] for x in runs if x["n"] == n and x["kind"] == code]
        print(f"(H2O){n} {code}: median {statistics.median(t):.2f} s, runs {t}")
