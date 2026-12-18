"""One wB97X/def2-SVP SCF of a linear alkane per process, on one of three routes:

  exact    exact short range (rsh_sr_exchange="link") and exact long range
           (rsh_lr_exchange="link") every iteration
  anchor   exact short range every iteration, long range by COSX on the (10, 14)
           grid anchored to exact erf LinK (rsh_lr_anchor="link")
  ace      the anchored long range plus the compressed short range
           (rsh_sr_ace=K)

One SCF per process so the peak RSS is that SCF's. Appends one JSON line to
--out (default results.jsonl beside this file).

usage: python run.py alkane_8 anchor [--k 3] [--budget 8]
"""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import ferric

HERE = Path(__file__).resolve().parent
MOLDIR = HERE.parents[1] / "testdata" / "molecules"
XC = "HYB_GGA_XC_WB97X"

ap = argparse.ArgumentParser()
ap.add_argument("mol")
ap.add_argument("route", choices=["exact", "anchor", "ace"])
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--budget", type=float, default=8.0)
ap.add_argument("--out", default=str(HERE / "results.jsonl"))
a = ap.parse_args()

mol = ferric.Molecule.from_xyz(str(MOLDIR / f"{a.mol}.xyz"))
bs = ferric.BasisSet.bundled("def2-svp")
kw = {"memory_budget_gb": a.budget, "screening": "csb"}
if a.route == "exact":
    kw.update(rsh_sr_exchange="link", rsh_lr_exchange="link")
else:
    kw.update(
        rsh_lr_exchange="cosx", cosx_grid=(10, 14), rsh_lr_anchor="link"
    )
    if a.route == "anchor":
        kw["rsh_sr_exchange"] = "link"
    else:
        kw["rsh_sr_ace"] = a.k

t0 = time.perf_counter()
res = ferric.run_dft(mol, bs, XC, **kw)
wall = time.perf_counter() - t0
ru = resource.getrusage(resource.RUSAGE_SELF)
row = {
    "mol": a.mol,
    "route": a.route,
    "k": a.k if a.route == "ace" else None,
    "converged": res.converged,
    "iters": res.iterations,
    "E": res.total_energy,
    "wall_s": round(wall, 1),
    # CPU seconds of the process (all threads): what a loaded box cannot skew
    # the way it skews wall time.
    "cpu_s": round(ru.ru_utime + ru.ru_stime, 1),
    "load_1min": round(os.getloadavg()[0], 1),
    "peak_rss_GB": round(ru.ru_maxrss / 1e6, 2),
    "rsh_lr": res.rsh_lr,
}
print(json.dumps(row), flush=True)
with open(a.out, "a") as f:
    f.write(json.dumps(row) + "\n")
