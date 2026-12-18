"""Compute (and cache to .npz) pair energies / features for every molecule.
usage: run_labels.py [--cache DIR] [--only A,B] [--bases dz,tz,qz]
"""

import argparse, os, sys, time
import numpy as np
import ferric
import geoms, pairlib as pl

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="results/cache")
ap.add_argument("--only", default="")
a = ap.parse_args()
os.makedirs(a.cache, exist_ok=True)
names = (
    a.only.split(",")
    if a.only
    else sorted(
        geoms.GEOMS,
        key=lambda n: (
            len(geoms.get(n)[0]) * 10 + sum(1 for s in geoms.get(n)[0] if s != "H")
        ),
    )
)
for n in names:
    f = f"{a.cache}/{n}.npz"
    if os.path.exists(f):
        continue
    s, p = geoms.get(n)
    mol = ferric.Molecule.from_arrays(s, p)
    t = time.time()
    print(n, flush=True)
    o = pl.analyze(mol, mol.atomic_numbers(), np.array(mol.coords_bohr()), log=print)
    np.savez(
        f + ".tmp.npz",
        **{k: np.asarray(v) for k, v in o.items() if v is not None},
        symbols=np.array(s),
        coords=p,
    )
    os.rename(f + ".tmp.npz", f)
    print(f"  done {n} in {time.time() - t:.0f}s", flush=True)
