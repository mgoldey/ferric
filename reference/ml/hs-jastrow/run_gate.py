"""Brute-force expressivity gate sweep.  Appends one JSON line per (system, variant, rank).
usage: python run_gate.py OUT.jsonl SYS:BASIS ...   (SYS in H6,H2O,N2)  [env: VARIANTS, RANKS, SCALES, LOCAL]
"""

import sys, os, json, time
import numpy as np
from hsj_systems import load
from hsj_core import FCISpace
from hsj_opt import optimize, pct

out = sys.argv[1]
specs = sys.argv[2:]
variants = os.environ.get("VARIANTS", "hf,orb,rot").split(",")
ranks = [
    int(r) if r != "full" else "full"
    for r in os.environ.get("RANKS", "1,2,3,4,6,full").split(",")
]
scales = [float(x) for x in os.environ.get("SCALES", "1.0,2.0").split(",")]
local = os.environ.get("LOCAL", "boys")
nstart = int(os.environ.get("NSTART", "5"))
done = set()
if os.path.exists(out):
    for l in open(out):
        d = json.loads(l)
        done.add(
            (d["sys"], d["basis"], d["scale"], d["local"], d["variant"], str(d["rank"]))
        )

for spec in specs:
    name, basis = spec.split(":")
    for sc in scales:
        s = load(name, basis, sc, local=local)
        sp = FCISpace(s["n"], s["na"], s["nb"])
        for var in variants:
            for r in ranks:
                if r != "full" and r > s["n"]:
                    continue
                key = (name, basis, sc, local, var, str(r))
                if key in done:
                    continue
                t = time.time()
                if var == "spin":
                    ch = [("N", r), ("m", r)]
                else:
                    ch = [("N", r)]
                (E, x, it, nf), m = optimize(
                    s,
                    ch,
                    phi_opt=(var != "hf"),
                    rotate=(var == "rot"),
                    nstart=nstart,
                    space=sp,
                    seed=1,
                )
                rec = dict(
                    sys=name,
                    basis=basis,
                    scale=sc,
                    local=local,
                    variant=var,
                    rank=r,
                    n=s["n"],
                    E=E,
                    E_hf=s["E_hf"],
                    E_fci=s["E_fci"],
                    pct=pct(E, s),
                    nparam=m.size,
                    it=it,
                    nfev=nf,
                    sec=time.time() - t,
                )
                print(json.dumps(rec), flush=True)
                open(out, "a").write(json.dumps(rec) + "\n")
