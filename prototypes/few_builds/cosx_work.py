"""Load-independent work counts: LinK erfc quartets vs COSX erfc kernel work.

python cosx_work.py N [GRID]      (GRID default 25,110,none)

COSX's kernel is >95% of its time (FERRIC_TIMING phase table), so its work is
the kept (shell pair x point) count and the primitive-pair x point count,
parsed from FERRIC_TIMING's per-L table, which a child process prints on drop.
LinK's work is its computed quartet count. Wall times are printed too but the
box is shared; the counts are the scaling evidence.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHILD = r"""
import sys, time, numpy as np, ferric
sys.path.insert(0, %r)
from cosx_cost import density
n, g = int(sys.argv[1]), sys.argv[2].split(",")
grid = (int(g[0]), int(g[1]), g[2])
mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{n}.xyz")
ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled("def2-svp"))
d, _ = density(n)
t = time.perf_counter()
ints.cosx_k(d, grid=grid, operator="erfc", omega=0.3)
print("COSX_WALL", time.perf_counter() - t, flush=True)
if sys.argv[3] == "1":
    t = time.perf_counter()
    _, st = ints.link_k(d, operator="erfc", omega=0.3, thresh=1e-12, screening="csb")
    print("LINK", time.perf_counter() - t, st["quartets"], flush=True)
"""


def main():
    n = int(sys.argv[1])
    grid = sys.argv[2] if len(sys.argv) > 2 else "25,110,none"
    link = sys.argv[3] if len(sys.argv) > 3 else "1"
    env = dict(os.environ, FERRIC_TIMING="1")
    t = time.perf_counter()
    p = subprocess.run([sys.executable, "-c", CHILD % str(HERE), str(n), grid, link],
                       env=env, capture_output=True, text=True, check=True)
    out = p.stdout + p.stderr
    rows = re.findall(r"^\[timing\]\s+(\d)\s+(\d+)\s+(\d+)\s+[\d.]+\s+([\d.]+)", out, re.M)
    npts = int(re.search(r"COSX \((\d+) pts", out).group(1))
    pair_pts = sum(int(r[1]) for r in rows)
    prim_pts = sum(int(r[2]) for r in rows)
    r = dict(n=n, grid=grid, npts=npts, pair_pts=pair_pts, prim_pts=prim_pts,
             pairs_per_pt=pair_pts / npts,
             cosx_wall=float(re.search(r"COSX_WALL ([\d.]+)", out).group(1)))
    m = re.search(r"LINK ([\d.]+) (\d+)", out)
    if m:
        r.update(link_wall=float(m.group(1)), quartets=int(m.group(2)))
    print(json.dumps(r), f"({time.perf_counter() - t:.0f} s)", flush=True)
    with open(HERE / "work.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
