"""Phase 2: optimise rank-r Jastrow-Slater (orbital-opt, no K), expand by Gauss-Hermite HS, report
(a) NOCI == FCI-space energy of the quadrature state, (b) |E_q - E_brute| vs q.
usage: python run_hs.py OUT.jsonl SYS:BASIS:SCALE:RANK ..."""

import sys, json, time, itertools
import numpy as np
from scipy.optimize import minimize
from hsj_systems import load
from hsj_core import FCISpace, JS
from hsj_opt import init_x, pct
from hsj_hs import hs_nodes, fci_amplitudes, noci_energy

out = sys.argv[1]
QS = [
    int(q) for q in __import__("os").environ.get("QS", "3,4,5,6,7,8,9,10,12").split(",")
]
NOCI_MAX_K = int(__import__("os").environ.get("NOCI_MAX_K", "1100"))
for spec in sys.argv[2:]:
    name, basis, sc, r = spec.split(":")
    sc = float(sc)
    r = int(r)
    s = load(name, basis, sc)
    sp = FCISpace(s["n"], s["na"], s["nb"])
    n = s["n"]
    m = JS(sp, s["h"], s["eri"], s["ec"], [("N", r)], True, False)
    rng = np.random.default_rng(3)
    best = None
    for _ in range(6):
        x0 = init_x(m, s, rng)
        res = minimize(
            m.fg,
            x0,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=4000, maxfun=8000, ftol=1e-15, gtol=1e-9, maxcor=30),
        )
        if best is None or res.fun < best.fun:
            best = res
    x = best.x
    Eb = best.fun
    a, b = m.slices[0]
    V = x[a : a + n * r].reshape(n, r)
    lam = x[a + n * r : b]
    C = m.Cmat(x)
    # |x| range: spread of v.n over the determinants (what the Gaussian has to cover)
    vn = sp.A @ V
    spread = [float((vn[:, g].max() * 2 - vn[:, g].min() * 2)) for g in range(r)]
    base = dict(
        sys=name,
        basis=basis,
        scale=sc,
        rank=r,
        E_brute=Eb,
        pct=pct(Eb, s),
        E_hf=s["E_hf"],
        E_fci=s["E_fci"],
        lam=lam.tolist(),
        vnorm=np.linalg.norm(V, axis=0).tolist(),
        a_max=[float(np.sqrt(abs(lam[g])) * spread[g]) for g in range(r)],
    )
    for q in QS:
        t = time.time()
        Wk, dk = hs_nodes(lam, V, q)
        rec = dict(base, q=q, K=len(Wk))
        psi = fci_amplitudes(sp, C, Wk, dk)
        nr = np.abs(psi).max()
        ps = psi.real if np.abs(psi.imag).max() < 1e-9 * nr else None
        if ps is None:
            ps = psi  # complex (cannot happen for a real-J product of conjugate pairs)
        sg = sp.sigma(s["h"], s["eri"], ps.real) + 1j * sp.sigma(
            s["h"], s["eri"], ps.imag
        )
        Eq = (np.vdot(ps, sg) / np.vdot(ps, ps)).real + s["ec"]
        rec["E_q"] = Eq
        rec["dE_vs_brute"] = Eq - Eb
        if len(Wk) <= NOCI_MAX_K:
            En, Ei = noci_energy(s["h"], s["eri"], C, Wk, dk)
            rec["E_noci"] = En + s["ec"]
            rec["noci_minus_fcispace"] = En + s["ec"] - Eq
        rec["sec"] = time.time() - t
        print(json.dumps(rec), flush=True)
        open(out, "a").write(json.dumps(rec) + "\n")
