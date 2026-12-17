"""Cost and fixed-density error of the masked-density LinK cheap level vs exact erf LinK.

usage: mask_cost.py MOL R1,R2,... [--thresh 1e-10]
"""
import argparse, json, os, time
import numpy as np
import ferric
from few_lr import HERE, load_system, Route, rss_gb

ap = argparse.ArgumentParser(); ap.add_argument("mol"); ap.add_argument("radii")
ap.add_argument("--thresh", default="1e-10,1e-12"); a = ap.parse_args()
bs = ferric.BasisSet.bundled("def2-svp")
mol, D = load_system(a.mol, bs)
ints = ferric.AoIntegrals(mol, bs); w = 0.3
xyz = np.array(mol.coords_bohr()); at = np.asarray(ints.ao_atoms())
dist = np.sqrt(((xyz[:, None] - xyz[None]) ** 2).sum(-1))[np.ix_(at, at)]
def lk(Dm, th):
    t0 = time.perf_counter(); K, st = ints.link_k(np.ascontiguousarray(Dm), operator="erf", omega=w, thresh=th, screening="csb")
    return time.perf_counter() - t0, np.asarray(K), st["quartets"]
t, Kex, q = lk(D, 1e-12)
rec = dict(mol=a.mol, nao=D.shape[0], t_exact=t, q_exact=q, rows=[])
print(rec, flush=True)
for th in map(float, a.thresh.split(",")):
    for R in map(float, a.radii.split(",")):
        t, K, q = lk(D * (dist < R), th)
        r = dict(R=R, thresh=th, t=t, quartets=q, ratio_t=t / rec["t_exact"], ratio_q=q / rec["q_exact"],
                 dEx_uEh=-0.25 * float(np.vdot(D, K - Kex)) * 1e6)
        rec["rows"].append(r); print(r, flush=True)
rec["load1"] = os.getloadavg()[0]
with open(HERE / "mask_cost.jsonl", "a") as fh: fh.write(json.dumps(rec) + "\n")
