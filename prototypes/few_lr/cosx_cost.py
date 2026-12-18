"""Per-call cost of COSX erf exchange on crude grids vs exact erf LinK (guess density).

usage: cosx_cost.py MOL 10:14,15:26,20:50 [--no-link] [--reps 1]
Each grid is RADIAL:ANGULAR[:PRUNE]. Also the fixed-density E_x error vs LinK and the error
of the anchored increment K_c(D) - K_c(D') vs K_ex(D) - K_ex(D') for D' = a perturbed D.
"""
import argparse
import json
import os
import time

import numpy as np

import ferric
from few_lr import HERE, load_system, rss_gb

ap = argparse.ArgumentParser()
ap.add_argument("mol"); ap.add_argument("grids")
ap.add_argument("--no-link", action="store_true"); ap.add_argument("--reps", type=int, default=1)
a = ap.parse_args()
bs = ferric.BasisSet.bundled("def2-svp")
mol, D = load_system(a.mol, bs)
ints = ferric.AoIntegrals(mol, bs); w = 0.3
D = np.ascontiguousarray(0.5 * (D + D.T))


def timed(f):
    best, out = None, None
    for _ in range(a.reps):
        t0 = time.perf_counter(); out = f(); dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best, out


rec = dict(mol=a.mol, nao=D.shape[0], threads=os.environ.get("RAYON_NUM_THREADS"), rows=[])
Kex = None
if not a.no_link:
    rec["t_link"], Kex = timed(lambda: np.asarray(
        ints.link_k(D, operator="erf", omega=w, screening="csb")[0]))
    print(rec, flush=True)
for g in a.grids.split(","):
    p = g.split(":"); grid = (int(p[0]), int(p[1])) + ((p[2],) if len(p) > 2 else ())
    t, K = timed(lambda: np.asarray(ints.cosx_k(D, grid=grid, operator="erf", omega=w)))
    K = 0.5 * (K + K.T)
    r = dict(grid=g, t=t, rss=rss_gb())
    if Kex is not None:
        r["ratio"] = t / rec["t_link"]
        r["dEx_uEh"] = -0.25 * float(np.vdot(D, K - Kex)) * 1e6
    rec["rows"].append(r); print(r, flush=True)
rec["peak_rss_GB"] = rss_gb(); rec["load1"] = os.getloadavg()[0]
with open(HERE / "cosx_cost.jsonl", "a") as fh:
    fh.write(json.dumps(rec) + "\n")
