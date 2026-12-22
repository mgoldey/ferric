"""Run the cross-code inputs and record wall time and final energy.

usage (fire):
    python tools/run_timings.py inputs results.json pbe0-df ferric,pyscf 1,2,4

A (case, code, n) that already has a successful row in the results file is
skipped; a failed row is run again and replaced. Each run is capped at
--timeout seconds (a run over it is recorded as failed, returncode "timeout").
--repeats bounds the repeats of a run shorter than --repeat-under seconds.
--require-ok makes the exit status non-zero if any row failed (smoke tests).
Threads per run come from the THREADS environment variable (default 4).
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
import tqdm
import fire
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Settings for the run_timings.py script."""

    ferric_bin: str = "ferric"
    pyscf_py: str = sys.executable
    psi4_cmd: str = "psi4"
    threads: int = 4


settings = Settings()
ferric = settings.ferric_bin
pyscf_py = settings.pyscf_py
psi4 = settings.psi4_cmd.split()
threads = str(settings.threads)


def normalize_input_list(inputs):
    """Normalize a list of inputs to a list of objects."""

    if isinstance(inputs, str):
        inputs = inputs.lstrip("[").rstrip("]").strip()
        inputs = inputs.lstrip("(").rstrip(")").strip()
        inputs = [x for x in inputs.split(",") if x]
    elif isinstance(inputs, (list, tuple)):
        inputs = list(inputs)
    elif isinstance(inputs, int):
        inputs = [str(inputs)]
    else:
        raise TypeError(f"Invalid input type: {type(inputs)}")
    return inputs


def main(
    inputs="inputs",
    results="results.json",
    cases="pbe0-df",
    codes="ferric",
    ns="1,2,4,8,16",
    repeat_under=20.0,
    repeats=3,
    timeout=7200.0,
    require_ok=False,
):
    inp = Path(inputs)
    res = Path(results)
    case_list = normalize_input_list(cases)
    code_list = normalize_input_list(codes)
    # ints, as the results file stores them: a str here never matched a
    # recorded row, so every finished run was repeated and appended again.
    ns_list = [int(n) for n in normalize_input_list(ns)]
    repeat_under = float(repeat_under)
    timeout = float(timeout)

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
            return [ferric, f"w{n}.toml"], {"RAYON_NUM_THREADS": threads}
        if code == "pyscf":
            return [pyscf_py, "-I", f"w{n}.py"], {
                "OMP_NUM_THREADS": threads,
                "OPENBLAS_NUM_THREADS": threads,
            }
        if code == "psi4":
            return [*psi4, "-n", threads, f"w{n}.in", f"w{n}.out"], {
                "OMP_NUM_THREADS": threads,
                "OPENBLAS_NUM_THREADS": threads,
            }
        if code == "nwchem":
            return [
                "mpirun",
                "--allow-run-as-root",
                "--oversubscribe",
                "-np",
                threads,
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

    results = json.loads(res.read_text()) if res.exists() else []
    done = {(r["case"], r["code"], int(r["n"])) for r in results if r["ok"]}
    failed = []
    for case in tqdm.tqdm(case_list, desc="Cases", unit="case"):
        for code in tqdm.tqdm(code_list, desc="Codes", unit="code"):
            d = inp / case / code
            for n in ns_list:
                if (case, code, n) in done or not any(d.glob(f"w{n}.*")):
                    continue
                cmd, extra = cmd_for(code, n)
                env = dict(base_env, **extra)
                times, e, ok, out, rc = [], None, True, "", None
                for _ in tqdm.trange(int(repeats)):
                    t0 = time.perf_counter()
                    try:
                        p = subprocess.run(
                            cmd,
                            cwd=d,
                            env=env,
                            capture_output=True,
                            text=True,
                            check=False,
                            timeout=timeout,
                        )
                        out, rc = p.stdout + p.stderr, p.returncode
                    except subprocess.TimeoutExpired as exc:
                        parts = [
                            x.decode(errors="replace") if isinstance(x, bytes) else x
                            for x in (exc.stdout, exc.stderr)
                            if x
                        ]
                        out, rc = "".join(parts), "timeout"
                    except FileNotFoundError as exc:
                        out, rc = str(exc), "not-found"
                    dt = time.perf_counter() - t0
                    (d / f"w{n}.log").write_text(out)
                    if rc != 0:
                        ok = False
                        break
                    times.append(dt)
                    e = energy(code, case, d, n, out)
                    if dt >= repeat_under:
                        break
                row = {
                    "case": case,
                    "code": code,
                    "n": n,
                    "ok": ok and e is not None,
                    "energy": e,
                    "seconds": statistics.median(times) if times else None,
                    "all_seconds": times,
                    "returncode": rc,
                }
                print(json.dumps(row), flush=True)
                if not row["ok"]:
                    failed.append((case, code, n))
                # A rerun replaces the earlier failed row for the same key.
                results = [
                    r
                    for r in results
                    if (r["case"], r["code"], int(r["n"])) != (case, code, n)
                ]
                results.append(row)
                res.write_text(json.dumps(results, indent=1))

    if require_ok and failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    fire.Fire(main)
