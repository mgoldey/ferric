"""Run the cross-code inputs and record wall time and final energy.

usage: run_timings.py INPUTS_DIR RESULTS_JSON CASES CODES NS [--repeat-under SECONDS]
Each run is a fresh process with 4 threads; wall time is the whole process
(start-up included). Runs shorter than --repeat-under are repeated 3 times
and the median is kept.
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

INP = Path(sys.argv[1])
RES = Path(sys.argv[2])
CASES = sys.argv[3].split(",")
CODES = sys.argv[4].split(",")
NS = [int(x) for x in sys.argv[5].split(",")]
REPEAT_UNDER = (
    float(sys.argv[7])
    if len(sys.argv) > 7 and sys.argv[6] == "--repeat-under"
    else 20.0
)
THREADS = "4"
FERRIC = os.environ.get("FERRIC_BIN", "ferric")
PY = os.environ.get("PYSCF_PY", sys.executable)
# The Ubuntu psi4 package needs the system python3.12 when python3 is newer.
PSI4 = os.environ.get("PSI4_CMD", "psi4").split()

base_env = {
    k: v
    for k, v in os.environ.items()
    if k
    not in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "MKL_NUM_THREADS",
    )
}


def cmd_for(code, n):
    if code == "ferric":
        return [FERRIC, f"w{n}.toml"], {"RAYON_NUM_THREADS": THREADS}
    if code == "pyscf":
        return [PY, "-I", f"w{n}.py"], {
            "OMP_NUM_THREADS": THREADS,
            "OPENBLAS_NUM_THREADS": THREADS,
        }
    if code == "psi4":
        return [*PSI4, "-n", THREADS, f"w{n}.in", f"w{n}.out"], {
            "OMP_NUM_THREADS": THREADS,
            "OPENBLAS_NUM_THREADS": THREADS,
        }
    if code == "nwchem":
        return [
            "mpirun",
            "--allow-run-as-root",
            "--oversubscribe",
            "-np",
            THREADS,
            "nwchem",
            f"w{n}.nw",
        ], {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    raise SystemExit(code)


def energy(code, case, d, n, stdout):
    if code == "ferric":
        pats = [
            r"Total energy\s*[=:]\s*(-?\d+\.\d+)",
            r"\benergy\s*=\s*(-?\d+\.\d+)\s*Hartree",
        ]
        if case == "rimp2":
            pats = [r"Total\s*=\s*(-?\d+\.\d+) Hartree"]
        text = stdout
    elif code == "pyscf":
        pats, text = [r"FINAL_ENERGY (-?\d+\.\d+)"], stdout
    elif code == "psi4":
        pats, text = (
            [r"FINAL_ENERGY (-?\d+\.\d+)"],
            (d / f"w{n}.out").read_text(errors="replace"),
        )
    else:
        pats, text = [r"Total DFT energy =\s*(-?\d+\.\d+)"], stdout
    for p in pats:
        m = re.findall(p, text)
        if m:
            return float(m[-1])
    return None


results = json.loads(RES.read_text()) if RES.exists() else []
done = {(r["case"], r["code"], r["n"]) for r in results}
for case in CASES:
    for code in CODES:
        d = INP / case / code
        for n in NS:
            if (case, code, n) in done or not any(d.glob(f"w{n}.*")):
                continue
            cmd, extra = cmd_for(code, n)
            env = dict(base_env, **extra)
            times, e, ok, out = [], None, True, ""
            for rep in range(3):
                t0 = time.perf_counter()
                p = subprocess.run(
                    cmd, cwd=d, env=env, capture_output=True, text=True, check=False
                )
                dt = time.perf_counter() - t0
                out = p.stdout + p.stderr
                (d / f"w{n}.log").write_text(out)
                if p.returncode != 0:
                    ok = False
                    break
                times.append(dt)
                e = energy(code, case, d, n, out)
                if dt >= REPEAT_UNDER:
                    break
            row = {
                "case": case,
                "code": code,
                "n": n,
                "ok": ok and e is not None,
                "energy": e,
                "seconds": statistics.median(times) if times else None,
                "all_seconds": times,
                "returncode": p.returncode,
            }
            print(json.dumps(row), flush=True)
            results.append(row)
            RES.write_text(json.dumps(results, indent=1))
