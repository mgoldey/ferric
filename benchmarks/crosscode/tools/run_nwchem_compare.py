"""Run the exact-integral PBE0 comparison against NWChem, alternating codes."""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

import fire

ENERGY = {
    "ferric": re.compile(r"energy\s*=\s*(-?\d+\.\d+) Hartree"),
    "nwchem": re.compile(r"Total DFT energy =\s*(-?\d+\.\d+)"),
}


def main(
    inputs="inputs",
    results="results-nwchem.json",
    ferric_case="pbe0-exact",
    rounds=3,
    water_ns="16,32",
):
    inp = Path(inputs).resolve()
    res = Path(results)
    water_ns = str(water_ns)
    ns = tuple(int(x) for x in water_ns.split(",") if x)
    logs = res.parent / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    ferric = os.environ.get("FERRIC_BIN", "ferric")
    threads = os.environ.get("THREADS", "4")
    nwchem = os.environ.get(
        "NWCHEM_CMD", f"mpirun --allow-run-as-root --oversubscribe -np {threads} nwchem"
    ).split()

    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS")
    }

    def job(code, n):
        if code == "ferric":
            cwd = inp / ferric_case / "ferric"
            return [ferric, f"w{n}.toml"], cwd, {"RAYON_NUM_THREADS": threads}
        cwd = inp / "pbe0-exact" / "nwchem"
        env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        return [*nwchem, f"w{n}.nw"], cwd, env

    runs = []
    for n in ns:
        for r in range(rounds):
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
                (logs / f"w{n}.{code}.r{r}.log").write_text(p.stdout + p.stderr)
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

    res.write_text(json.dumps({"ferric_case": ferric_case, "runs": runs}, indent=1))
    for n in ns:
        for code in ("ferric", "nwchem"):
            t = [x["seconds"] for x in runs if x["n"] == n and x["kind"] == code]
            print(f"(H2O){n} {code}: median {statistics.median(t):.2f} s, runs {t}")


if __name__ == "__main__":
    fire.Fire(main)
