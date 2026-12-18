"""How well does a cheap LR level reproduce the exact LR exchange RESPONSE?

P = D1 - D0, D0 the guess, D1 = aufbau of the exact Fock at D0 (one SCF step). For each cheap
level: rel = ||K_c(P) - K_ex(P)||_F / ||K_ex(P)||_F and q = <P,K_c(P)> / <P,K_ex(P)>, with K_c(P)
from the difference form K_c(D1) - K_c(D0) and (COSX) the direct unit-scaled form.

usage: resp.py MOL cosx:10:14,cosx:10:26,dfmo:-2 [--env-note]
"""
import argparse
import json

import numpy as np

import ferric
from few_lr import HERE, Engine, load_system

ap = argparse.ArgumentParser(); ap.add_argument("mol"); ap.add_argument("cheaps")
a = ap.parse_args()
bs = ferric.BasisSet.bundled("def2-svp")
mol, D0 = load_system(a.mol, bs)
eng = Engine(mol, bs)
C0 = eng.occ_of(D0); D0 = 2 * C0 @ C0.T
Jsr, Ksr = eng.sr_exact(D0); M, Eg = eng.grid(D0); Exc, Vxc = eng.vxc(D0)
F, _ = eng.assemble(D0, Jsr, M, Eg, Ksr, eng.lr_exact(D0), Exc, Vxc)
C1, D1 = eng.aufbau(F)
P = D1 - D0
sc = float(np.abs(P).max())
Kex = sc * np.asarray(eng.ints.link_k(np.ascontiguousarray(P / sc), operator="erf", omega=eng.w,
                                      screening="csb")[0])
nrm = np.linalg.norm(Kex); e_ex = float(np.vdot(P, Kex))
rec = dict(mol=a.mol, nao=eng.nao, rms_P=float(np.sqrt(np.mean(P ** 2))), rows=[])
for c in a.cheaps.split(","):
    e = Engine(mol, bs, cheap=c)
    forms = {"diff": e.lr_cheap(C1) - e.lr_cheap(C0)}
    if c.startswith("cosx"):
        forms["direct"] = e.lr_cheap_delta(P)
    for f, Kc in forms.items():
        r = dict(cheap=c, form=f, rel=float(np.linalg.norm(Kc - Kex) / nrm),
                 q=float(np.vdot(P, Kc)) / e_ex, t=e.t["lr_cheap"] / e.n["lr_cheap"])
        rec["rows"].append(r); print(r, flush=True)
    del e
with open(HERE / "resp.jsonl", "a") as fh:
    fh.write(json.dumps(rec) + "\n")
