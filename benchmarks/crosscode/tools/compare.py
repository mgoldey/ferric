"""ferric vs PySCF, Psi4 and NWChem: energy parity on committed inputs.

usage: python3 tools/compare.py inputs OUTDIR [--check]

Runs inputs/parity/<method>/<code>/<system>.* (written by gen_inputs.py, which
is where the matched settings live), one process per run. OUTDIR receives
parity.json, parity.md and runs/<method>/<code>/<system>/: each run's inputs,
its stdout.log and every file the code wrote. With --check the
exit status is 1 if a run failed or a code's energy differs from ferric's by
more than the method's threshold. FERRIC_BIN, PYSCF_PY, PSI4_CMD and THREADS
override the commands.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODES = ("ferric", "pyscf", "psi4", "nwchem")
METHODS = {"rhf": "RHF", "pbe0": "PBE0", "rimp2": "RI-MP2"}
SYSTEMS = {"h2o": "H2O", "h2o-dimer": "(H2O)2", "benzene": "Benzene"}
THRESHOLDS_UHA = {"rhf": 1.0, "pbe0": 15.0, "rimp2": 5.0}
SUFFIX = {"ferric": "toml", "pyscf": "py", "psi4": "in", "nwchem": "nw"}


def jobs():
    return [(m, s, c) for m in METHODS for s in SYSTEMS for c in CODES]


def input_path(inputs: Path, method: str, system: str, code: str) -> Path:
    return inputs / "parity" / method / code / f"{system}.{SUFFIX[code]}"


def command(code: str, system: str, threads: str) -> tuple[list[str], dict[str, str]]:
    both = {"OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads}
    if code == "ferric":
        return [os.environ.get("FERRIC_BIN", "ferric"), f"{system}.toml"], {
            "RAYON_NUM_THREADS": threads
        }
    if code == "pyscf":
        return [os.environ.get("PYSCF_PY", sys.executable), "-I", f"{system}.py"], both
    if code == "psi4":
        psi4 = os.environ.get("PSI4_CMD", "psi4").split()
        return [*psi4, "-n", threads, f"{system}.in", f"{system}.out"], both
    mpi = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", threads]
    return [*mpi, "nwchem", f"{system}.nw"], {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }


def parse_energy(method: str, code: str, text: str) -> float | None:
    """The run's final total energy in Hartree, or None."""
    if code == "nwchem":
        patterns = {
            "rhf": r"Total SCF energy =\s*(-?\d+\.\d+)",
            "pbe0": r"Total DFT energy =\s*(-?\d+\.\d+)",
            # The RI-MP2 module prints this last, after the SCF's own output.
            "rimp2": r"Total MP2 energy\s+(-?\d+\.\d+)",
        }
        pattern = patterns[method]
    elif code == "ferric":
        pattern = (
            r"Total\s*=\s*(-?\d+\.\d+) Hartree"
            if method == "rimp2"
            else r"(?:Total energy\s*[=:]|\benergy\s*=)\s*(-?\d+\.\d+)"
        )
    else:
        pattern = r"FINAL_ENERGY (-?\d+\.\d+)"
    found = re.findall(pattern, text)
    return float(found[-1]) if found else None


def run(inputs: Path, outdir: Path, method: str, system: str, code: str, threads: str):
    source = input_path(inputs, method, system, code)
    # Each run gets a fresh directory holding a copy of its inputs, so nothing
    # lands beside the committed ones or leaks between runs.
    work = outdir / "runs" / method / code / system
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    for f in source.parent.glob(f"{system}.*"):
        shutil.copy(f, work)
    cmd, extra = command(code, system, threads)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    }
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            cmd,
            cwd=work,
            env=dict(env, **extra),
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=3600,
        )
        text, returncode = p.stdout + p.stderr, p.returncode
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        text, returncode = str(exc), type(exc).__name__
    seconds = time.perf_counter() - t0
    (work / "stdout.log").write_text(text)
    if code == "psi4" and (work / f"{system}.out").is_file():
        text = (work / f"{system}.out").read_text(errors="replace")
    return {
        "method": method,
        "system": system,
        "code": code,
        "energy": parse_energy(method, code, text),
        "returncode": returncode,
        "seconds": seconds,
    }


def _ferric(rows: list[dict]) -> dict:
    return {
        (r["method"], r["system"]): r["energy"]
        for r in rows
        if r["code"] == "ferric" and r["returncode"] == 0
    }


def failures(rows: list[dict]) -> list[str]:
    reference = _ferric(rows)
    out = []
    for r in rows:
        name = f"{r['method']} {r['system']} {r['code']}"
        if r["returncode"] != 0 or r["energy"] is None:
            out.append(
                f"{name}: run failed (exit {r['returncode']}, energy {r['energy']})"
            )
            continue
        e = reference.get((r["method"], r["system"]))
        if e is None:
            continue  # ferric's own row already failed
        diff = abs(r["energy"] - e) * 1e6
        if diff > THRESHOLDS_UHA[r["method"]]:
            out.append(
                f"{name}: {diff:.3f} uHa from ferric, over "
                f"{THRESHOLDS_UHA[r['method']]} uHa"
            )
    return out


def tables(rows: list[dict], threads: str) -> str:
    get = {(r["method"], r["system"], r["code"]): r for r in rows}
    reference = _ferric(rows)
    others = CODES[1:]
    lines = [
        "### Energy parity, def2-SVP, matched settings",
        "",
        "E(code) - E(ferric) in micro-Hartree.",
        "",
        "| System | Method | ferric (Ha) | " + " | ".join(others) + " |",
        "|:---|:---|---:|" + "---:|" * len(others),
    ]
    for method, label in METHODS.items():
        for system, sname in SYSTEMS.items():
            e = reference.get((method, system))
            cells = []
            for code in others:
                r = get.get((method, system, code))
                cells.append(
                    "failed"
                    if not r or r["energy"] is None or e is None
                    else f"{(r['energy'] - e) * 1e6:+.4f}"
                )
            shown = "failed" if e is None else f"{e:.8f}"
            lines.append(f"| {sname} | {label} | {shown} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Wall time of the whole process, seconds, {threads} threads, one run each.",
        "",
        "| System | Method | " + " | ".join(CODES) + " |",
        "|:---|:---|" + "---:|" * len(CODES),
    ]
    for method, label in METHODS.items():
        for system, sname in SYSTEMS.items():
            cells = [
                f"{get[method, system, c]['seconds']:.2f}"
                if (method, system, c) in get
                else "-"
                for c in CODES
            ]
            lines.append(f"| {sname} | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("inputs", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    threads = os.environ.get("THREADS", "4")
    args.outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, system, code in jobs():
        rows.append(
            run(args.inputs, args.outdir.resolve(), method, system, code, threads)
        )
        print(json.dumps(rows[-1]), flush=True)
        (args.outdir / "parity.json").write_text(json.dumps(rows, indent=1))
    report = tables(rows, threads)
    (args.outdir / "parity.md").write_text(report)
    print(report)
    bad = failures(rows)
    for message in bad:
        print(f"PARITY: {message}", file=sys.stderr)
    return 1 if (args.check and bad) else 0


if __name__ == "__main__":
    raise SystemExit(main())
