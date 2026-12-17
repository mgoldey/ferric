"""Per-call cost of the pieces the schedules trade, at the guess density (min of REPS).

usage: bench.py MOL [--cheap dfmo:-1,dfmo:-2,dfk:-1] [--reps 2] [--no-exact]
Times: exact SR J+K (fused erfc jk, csb), exact LR K (erf LinK, csb), split-RI-J (jkfit),
cheap LR K builders; plus each cheap builder's fixed-density E_x error vs exact LR K.
"""
import argparse
import json
import os
import time

import numpy as np

import ferric
from few_lr import HERE, Engine, load_system, rss_gb


def tmin(f, reps):
    best, out = None, None
    for _ in range(reps):
        t0 = time.perf_counter(); out = f(); dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best, out


ap = argparse.ArgumentParser()
ap.add_argument("mol")
ap.add_argument("--cheap", default="dfmo:-1,dfmo:-2")
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--no-exact", action="store_true")
ap.add_argument("--out", default=str(HERE / "bench.jsonl"))
a = ap.parse_args()
bs = ferric.BasisSet.bundled("def2-svp")
mol, D = load_system(a.mol, bs)
eng = Engine(mol, bs, need_rij=True)
C = eng.occ_of(D)
D = 2 * C @ C.T
rec = dict(mol=a.mol, nao=eng.nao, nocc=eng.nocc, threads=os.environ.get("RAYON_NUM_THREADS"))
Kex = None
if not a.no_exact:
    rec["t_sr_jk"], _ = tmin(lambda: eng.ints.jk(D, operator="erfc", omega=eng.w,
                                                   screening="csb"), a.reps)
    rec["t_lr_link"], Kex = tmin(lambda: np.asarray(eng.ints.link_k(
        D, operator="erf", omega=eng.w, screening="csb")[0]), a.reps)
    print(rec, flush=True)
rec["t_rij"], _ = tmin(lambda: eng.rij.j(D), a.reps)
print(rec, flush=True)
for c in a.cheap.split(","):
    e2 = Engine.__new__(Engine)
    e2.__dict__.update({k: v for k, v in eng.__dict__.items()})
    kind, extra = c.split(":")
    from few_lr import omega_aux
    e2.aux = omega_aux(mol.atomic_numbers(), int(extra)); e2.cheap_mode = kind
    naux = e2.aux.n_functions(mol)
    t0 = time.perf_counter()
    if kind == "dfk":
        e2.dfk = eng.ints.df_jk(e2.aux, operator="erf", omega=eng.w, memory_budget_gb=6.0)
        e2.dfk.k_occ(np.zeros((eng.nao, 1)))
    ts = time.perf_counter() - t0
    t, Kc = tmin(lambda: e2.lr_cheap(C), a.reps)
    r = dict(naux=naux, t_setup=ts, t=t, rss=rss_gb())
    if Kex is not None:
        r["dEx_uEh"] = -0.25 * eng.c_lr * float(np.vdot(D, Kc - Kex)) * 1e6
    rec[c] = r
    print(c, r, flush=True)
    del e2
rec["peak_rss_GB"] = rss_gb(); rec["load1"] = os.getloadavg()[0]
print(json.dumps(rec), flush=True)
with open(a.out, "a") as fh:
    fh.write(json.dumps(rec) + "\n")
