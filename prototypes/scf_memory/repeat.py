"""Several run_dft calls in ONE Python process (as lr_aux_scf.py loops do).

usage: repeat.py N [--budget GB] [--calls K]

Prints RSS after each call and the peak RSS during each call (VmHWM reset per
call through /proc/self/clear_refs), so memory the allocator keeps after a call
shows up as a raised floor for the next one.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import ferric

ROOT = Path(__file__).resolve().parents[2]


def kb(key: str) -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1])
    return -1


def reset_hwm() -> None:
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")  # resets VmHWM to the current RSS
    except OSError:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--calls", type=int, default=3)
    a = ap.parse_args()
    mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/alkane_{a.n}.xyz"))
    bs = ferric.BasisSet.bundled("def2-svp")
    kw = dict(rsh_sr_exchange="link", screening="csb")
    if a.budget is not None:
        kw["memory_budget_gb"] = a.budget
    print(f"C{a.n} budget {a.budget}: rss before {kb('VmRSS') / 1e6:.2f} GB", flush=True)
    for i in range(a.calls):
        reset_hwm()
        t = time.perf_counter()
        r = ferric.run_dft(mol, bs, "HYB_GGA_XC_WB97X", **kw)
        print(f"call {i}: E {r.total_energy:.10f}  peak {kb('VmHWM') / 1e6:.2f} GB  "
              f"rss after {kb('VmRSS') / 1e6:.2f} GB  {time.perf_counter() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
