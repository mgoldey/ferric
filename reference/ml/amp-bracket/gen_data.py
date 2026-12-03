"""Build and cache per-geometry quantities (g, Fock blocks, Boys centres, RI-MP2 energy) as .npz.

usage: gen_data.py OUTDIR [--ntrain 200] [--nheld 20] [--nood 30]
"""

import argparse, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ampbracket import System
from geoms import OOD, TRAIN, distort

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--ntrain", type=int, default=200)
ap.add_argument("--nheld", type=int, default=20)
ap.add_argument("--nood", type=int, default=30)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
jobs = []
for m in TRAIN:
    jobs += [(m, "train", s) for s in range(a.ntrain)]
    jobs += [(m, "held", 10_000 + s) for s in range(a.nheld)]
for m in OOD:
    jobs += [(m, "ood", 20_000 + s) for s in range(a.nood)]
t0 = time.time()
for n, (m, split, seed) in enumerate(jobs):
    f = out / f"{m}_{split}_{seed}.npz"
    if f.exists():
        continue
    el, xyz = distort(m, seed)
    S = System(el, xyz)
    assert S.localized_converged
    np.savez(
        f,
        g=S.g,
        foo=S.foo,
        ev=S.ev,
        e_occ=S.e_occ,
        centers=S.centers,
        n_core=S.n_core,
        e_rimp2=S.e_rimp2,
        dmin=S.dmin,
        xyz=xyz,
        el=np.array(el),
        mol=m,
        split=split,
    )
    if n % 25 == 0:
        print(n, len(jobs), m, split, f"{time.time() - t0:.0f}s", flush=True)
