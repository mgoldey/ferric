"""Larger systems: DQG and DQG + ONE T2 block (M1 class ci).  Not the full T2: a lower-cost partial reference
(valid bound, weaker than full T2).  usage: t2block.py SYSTEM X [ci=1] [kind=M1]"""

import sys, json, time, numpy as np
import cutgen, nrep

name, x = sys.argv[1], float(sys.argv[2])
ci = int(sys.argv[3]) if len(sys.argv) > 3 else 1
kind = sys.argv[4] if len(sys.argv) > 4 else "M1"
s, prob, T2 = cutgen.load(name, x)
print(name, x, "dims", T2.dims(), "nz", T2.nz, "n3", T2.n3, flush=True)
t = time.time()
import refsdp

r0 = refsdp.solve(prob)
print(
    "DQG",
    r0["e"],
    r0["status"],
    "%.0fs" % (time.time() - t),
    "gap mEh",
    1e3 * (s["e_fci"] - r0["e"]),
    flush=True,
)
t = time.time()
import os

r1 = nrep.solve_master(
    prob,
    T2,
    full=((kind, ci),),
    solver=os.environ.get("NREP_SOLVER", "CLARABEL"),
    tol=float(os.environ.get("NREP_TOL", "1e-9")),
)
print(
    "DQG+%s class %d" % (kind, ci),
    r1["e"],
    r1["status"],
    "%.0fs" % (time.time() - t),
    "gap mEh",
    1e3 * (s["e_fci"] - r1["e"]),
    flush=True,
)
json.dump(
    dict(
        system=name,
        x=x,
        e_fci=s["e_fci"],
        e_dqg=r0["e"],
        e_blk=r1["e"],
        st=(r0["status"], r1["status"]),
        block=(kind, ci),
        dims=T2.dims(),
    ),
    open(f"{cutgen.CACHE}/block_{name}_{x:.3f}_{kind}{ci}.json", "w"),
)
