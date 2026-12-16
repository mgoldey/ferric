"""Per-component cost and response fidelity of cheap Fock pieces.

At the converged density D (reference cache) and a perturbation delta = 1e-3 x (unit-rms
D_minao - D_ref), each candidate cheap piece P is compared with its exact counterpart on
the RESPONSE: rel = ||P(D+delta) - P(D) - [X(D+delta) - X(D)]|| / ||total exact Fock
response||. The anchored model only needs the response, so rel is a proxy for the
outer-loop contraction q. Times are per call at D (one thread, shared box)."""
import json, sys, time
import numpy as np
import ferric
from fi import Sys, HERE, minao_guess, XC
from lr_aux import trimmed

name = sys.argv[1]
s = Sys(name)
z = np.load(HERE / f".cache/ref_{name}.npz")
d = z["d"]
g = minao_guess(s) - d
delta = 1e-3 * g / np.sqrt(np.mean(g ** 2))
dp = d + delta


def timed(f, x):
    t = time.perf_counter(); r = f(x); return r, time.perf_counter() - t


def resp(f):
    a, t = timed(f, d)
    b, _ = timed(f, dp)
    return b - a, t


# exact pieces (weights as they enter F)
ex = {}
ex["J"] = resp(s.j)
ex["Klr"] = resp(lambda x: -0.5 * s.c_lr * s.k_lr(x))
ex["Ksr"] = resp(lambda x: -0.5 * s.c_sr * s.k_sr_exact(x))
ex["XC"] = resp(lambda x: s.vxc(x)[1])
tot = sum(v[0] for v in ex.values())
ntot = np.linalg.norm(tot)
rows = {k: dict(t=v[1], norm_rel=np.linalg.norm(v[0]) / ntot) for k, v in ex.items()}
small = ferric.BasisSet.bundled("def2-svp-rifit")
cand = {
    "J:svp-rifit": ("J", lambda x: np.asarray(s.ints.split_ri_j(small).j(x)) if False else np.asarray(jsmall.j(x))),
    "Klr:trim0.3": ("Klr", lambda x: -0.5 * s.c_lr * s.k_fit(x, "erf", lr03)),
    "Ksr:fit-jkfit": ("Ksr", lambda x: -0.5 * s.c_sr * s.k_fit(x, "erfc", s.aux)),
    "Ksr:fit-svp-rifit": ("Ksr", lambda x: -0.5 * s.c_sr * s.k_fit(x, "erfc", small)),
    "Ksr:frozen": ("Ksr", lambda x: np.zeros_like(x)),
    "Ksr:link1e-8": ("Ksr", lambda x: -0.5 * s.c_sr * np.asarray(s.ints.link_k(x, operator="erfc", omega=s.omega, thresh=1e-8, screening="csb")[0])),
    "XC:50x110": ("XC", lambda x: np.asarray(xc_med.eval(x)[1])),
    "XC:40x50": ("XC", lambda x: np.asarray(xc_coarse.eval(x)[1])),
    "XC:30x26": ("XC", lambda x: np.asarray(xc_vc.eval(x)[1])),
}
jsmall = s.ints.split_ri_j(small)
lr03 = trimmed(s.mol, 0.3, 9)[0]
if s.nao <= 250:
    xc_med = s.ints.xc_functional(XC, grid_radial=50, grid_angular=110, grid_prune="none")
    xc_coarse = s.ints.xc_functional(XC, grid_radial=40, grid_angular=50, grid_prune="none")
    xc_vc = s.ints.xc_functional(XC, grid_radial=30, grid_angular=26, grid_prune="none")
else:  # memory: three more grids at W16/C20; the lite model uses the production grid anyway
    for k in ("XC:50x110", "XC:40x50", "XC:30x26"):
        cand.pop(k)
if s.nao > 400:  # costs ~ an exact build; C8 already shows it (1.7e-7, 0.5x LinK 1e-12)
    cand.pop("Ksr:link1e-8")
for k, (piece, f) in cand.items():
    r, t = resp(f)
    rows[k] = dict(t=t, rel_err=float(np.linalg.norm(r - ex[piece][0]) / ntot))
    print(f"{name} {k:20s} t {t:6.2f}s  response error / total response {rows[k]['rel_err']:.2e}", flush=True)
for k in ex:
    print(f"{name} exact {k:6s} t {rows[k]['t']:6.2f}s  |response| / total {rows[k]['norm_rel']:.3f}", flush=True)
json.dump(rows, open(HERE / f"results/resp_{name}.json", "w"), indent=1)
