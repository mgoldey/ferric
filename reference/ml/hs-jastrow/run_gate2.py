"""Gate sweep with rank continuation (warm start from rank r-1) + random multistarts.
usage: python run_gate2.py OUT.jsonl SYS:BASIS ...   env: VARIANTS RANKS SCALES NSTART LOCAL
Every energy is a Rayleigh quotient of an explicit state, so taking the min over runs is legitimate.
"""

import sys, os, json, time
import numpy as np
from scipy.optimize import minimize
from hsj_systems import load
from hsj_core import FCISpace, JS
from hsj_opt import init_x, hf_orbitals, pct

out = sys.argv[1]
variants = os.environ.get("VARIANTS", "hf,orb,rot").split(",")
ranks = [
    int(r) if r != "full" else "full"
    for r in os.environ.get("RANKS", "1,2,3,4,5,6,full").split(",")
]
scales = [float(x) for x in os.environ.get("SCALES", "1.0,2.0").split(",")]
local = os.environ.get("LOCAL", "boys")
nstart = int(os.environ.get("NSTART", "3"))
maxiter = int(os.environ.get("MAXITER", "3000"))
done = set()
if os.path.exists(out):
    for l in open(out):
        d = json.loads(l)
        done.add(
            (d["sys"], d["basis"], d["scale"], d["local"], d["variant"], str(d["rank"]))
        )


def run(m, x0):
    r = minimize(
        m.fg,
        x0,
        jac=True,
        method="L-BFGS-B",
        options=dict(
            maxiter=maxiter, maxfun=2 * maxiter, ftol=1e-14, gtol=1e-7, maxcor=30
        ),
    )
    return r.fun, r.x, r.nit


def embed(mold, xold, mnew, rng):
    """Map a rank-(r-1) (or any) solution into mnew's parameter vector."""
    xn = np.zeros(mnew.size)
    n = mnew.n
    (kind, rn), (_, ro) = mnew.ch[0], mold.ch[0]
    a, b = mnew.slices[0]
    ao, bo = mold.slices[0]
    if rn == "full":
        J = mold.Jmat(xold, 0)
        xn[a:b] = J[mnew.iu]
    else:
        V = xold[ao : ao + n * ro].reshape(n, ro)
        lam = xold[ao + n * ro : bo]
        Vn = np.concatenate([V, 0.1 * rng.normal(size=(n, rn - ro))], axis=1)
        ln = np.concatenate([lam, rng.choice([-1, 1], size=rn - ro) * 0.05])
        xn[a : a + n * rn] = Vn.reshape(-1)
        xn[a + n * rn : b] = ln
    if mnew.phi_opt:
        xn[mnew.oC : mnew.oC + mnew.nC] = mold.Cmat(xold).reshape(-1)
    if mnew.rotate and mold.rotate:
        xn[mnew.oA :] = xold[mold.oA :]
    return xn


for spec in sys.argv[2:]:
    name, basis = spec.split(":")
    for sc in scales:
        s = load(name, basis, sc, local=local)
        sp = FCISpace(s["n"], s["na"], s["nb"])
        for var in variants:
            rng = np.random.default_rng(7)
            prev = None
            for r in ranks:
                if r != "full" and r > s["n"]:
                    continue
                key = (name, basis, sc, local, var, str(r))
                t = time.time()
                chs = [("N", r), ("m", r)] if var == "spin" else [("N", r)]
                m = JS(sp, s["h"], s["eri"], s["ec"], chs, var != "hf", var == "rot")
                if var == "hf":
                    m.C0 = hf_orbitals(s)
                cands = []
                if prev is not None:
                    cands.append(embed(prev[0], prev[1], m, rng))
                for _ in range(nstart):
                    cands.append(init_x(m, s, rng))
                best = None
                for x0 in cands:
                    E, x, it = run(m, x0)
                    if best is None or E < best[0]:
                        best = (E, x, it)
                prev = (m, best[1])
                if key in done:
                    continue
                rec = dict(
                    sys=name,
                    basis=basis,
                    scale=sc,
                    local=local,
                    variant=var,
                    rank=r,
                    n=s["n"],
                    E=best[0],
                    E_hf=s["E_hf"],
                    E_fci=s["E_fci"],
                    pct=pct(best[0], s),
                    nparam=m.size,
                    it=best[2],
                    sec=time.time() - t,
                )
                print(json.dumps(rec), flush=True)
                open(out, "a").write(json.dumps(rec) + "\n")
