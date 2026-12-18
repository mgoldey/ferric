"""wB97X/def2-SVP through ferric's own run_dft with the native long-range exchange routes
(feature branch feat/rsh-lr-cosx): one SCF per process, so peak RSS is that SCF's.

  fitted   the default: SR and LR exchange from the two RI-K fitters
  cosx     LR exchange by COSX erf on --grid (no LR RI-K tensor)
  link     LR exchange by exact erf LinK every iteration (the reference)
  anchor   --cheap (cosx|fitted) LR exchange anchored to exact erf LinK at rms dD < --L,
           verified once at the converged density (run_dft's own gate, exact Fock)

SR exchange is exact LinK with CSB (rsh_sr_exchange="link") unless --sr fitted, in every route,
so the routes differ only in the LR band; with --sr link no route but "fitted" holds an RI-K
tensor (at C32 one def2-universal-jkfit K tensor is 8.7 GB). --tight converges to density_conv 1e-9 / energy_conv 1e-11.

usage: rundft_bench.py alkane_8 --route anchor --cheap cosx --grid 10:14 --L 1e-3
           [--tight] [--out rundft_results.jsonl]
"""

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import ferric

HERE = Path(__file__).resolve().parent
MOLDIR = HERE.parents[1] / "testdata" / "molecules"
XC = "HYB_GGA_XC_WB97X"

ap = argparse.ArgumentParser()
ap.add_argument("mol")
ap.add_argument("--route", choices=["fitted", "cosx", "link", "anchor"], required=True)
ap.add_argument("--cheap", choices=["cosx", "fitted"], default="cosx")
ap.add_argument("--grid", default="10:14")
ap.add_argument("--L", type=float, default=None)
ap.add_argument("--tight", action="store_true")
ap.add_argument("--sr", choices=["fitted", "link"], default="link")
ap.add_argument("--budget", type=float, default=8.0)
ap.add_argument("--out", default=str(HERE / "rundft_results.jsonl"))
a = ap.parse_args()

mol = ferric.Molecule.from_xyz(str(MOLDIR / f"{a.mol}.xyz"))
bs = ferric.BasisSet.bundled("def2-svp")
kw = {"memory_budget_gb": a.budget}
if a.sr == "link":
    kw.update(rsh_sr_exchange="link", screening="csb")
lr = a.cheap if a.route == "anchor" else a.route
if lr != "fitted":
    kw["rsh_lr_exchange"] = lr
if lr == "cosx":
    kw["cosx_grid"] = tuple(int(x) if x.isdigit() else x for x in a.grid.split(":"))
if a.route == "anchor":
    kw["rsh_lr_anchor"] = "link"
    if a.L is not None:
        kw["rsh_lr_anchor_threshold"] = a.L
if a.tight:
    kw.update(density_conv=1e-9, energy_conv=1e-11)

t0 = time.perf_counter()
res = ferric.run_dft(mol, bs, XC, **kw)
wall = time.perf_counter() - t0
ru = resource.getrusage(resource.RUSAGE_SELF)
cpu = ru.ru_utime + ru.ru_stime
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
row = dict(
    mol=a.mol,
    heavy=int(a.mol.split("_")[1]),
    nao=bs.n_functions(mol),
    route=a.route,
    sr=a.sr,
    budget=a.budget,
    cheap=a.cheap if a.route == "anchor" else None,
    grid=a.grid if lr == "cosx" else None,
    L=(a.L if a.L is not None else 1e-3) if a.route == "anchor" else None,
    tight=a.tight,
    converged=res.converged,
    iters=res.iterations,
    E=res.total_energy,
    wall=wall,
    cpu_s=cpu,
    scheme="lookahead2",
    peak_rss_GB=peak,
    rsh_lr=res.rsh_lr,
    threads=os.environ.get("RAYON_NUM_THREADS"),
)
print(json.dumps(row), flush=True)
with open(a.out, "a") as f:
    f.write(json.dumps(row) + "\n")
sys.exit(0 if res.converged else 1)
