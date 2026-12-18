"""Variance / coverage study at EQUAL numbers of evaluated triples.  usage: study2.py n [R]  ->  results/study_<n>.json
Population = all non-trivial unique triples (i<=j<=k, not i=j=k) of a water cluster; y_t = w_t e_t exact (cached) so every
estimate is scored against the true (T).  Draws are iid with replacement; budget M is calibrated so E[#distinct evaluated]
= frac*N (duplicates are evaluated once).  CV estimators are K=5-fold cross-fitted."""

import numpy as np, sys, json, time, os
from stt_est import *

n = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 else 300
fr_arg = [float(x) for x in sys.argv[3:]]


def proxy_uses_tv(lab):
    return "tv" in lab


pop = load(n)
N = pop["N"]
E = pop["E"]
P = pop["prox"]
ones = np.ones(N)
os.makedirs("results", exist_ok=True)
fracs = fr_arg or [0.05, 0.1, 0.2, 0.3, 0.5]
# (label, semi?, proxy, model, features)
ESTS = [
    ("uniform", False, ones, None, "tv"),
    ("IS[mp2]", False, P["mp2"], None, "tv"),
    ("IS[tv]", False, P["tv"], None, "tv"),
    ("semi IS[mp2]", True, P["mp2"], None, "tv"),
    ("semi IS[tv]", True, P["tv"], None, "tv"),
    ("IS[mp2]+lin(cheap)", False, P["mp2"], "lin", "cheap"),
    ("IS[mp2]+krr(cheap)", False, P["mp2"], "krr", "cheap"),
    ("IS[mp2]+lin(cheap+tv)", False, P["mp2"], "lin", "tv"),
    ("IS[tv]+lin(tv2)", False, P["tv"], "lin", "tv2"),
    ("IS[tv]+lin(cheap+tv)", False, P["tv"], "lin", "tv"),
    ("IS[tv]+krr(cheap+tv)", False, P["tv"], "krr", "tv"),
    ("semi IS[mp2]+lin(cheap)", True, P["mp2"], "lin", "cheap"),
    ("semi IS[mp2]+krr(cheap)", True, P["mp2"], "krr", "cheap"),
    ("semi IS[mp2]+lin(cheap+tv)", True, P["mp2"], "lin", "tv"),
    ("semi IS[tv]+lin(tv2)", True, P["tv"], "lin", "tv2"),
    ("semi IS[tv]+lin(cheap+tv)", True, P["tv"], "lin", "tv"),
    ("semi IS[tv]+krr(cheap+tv)", True, P["tv"], "krr", "tv"),
]
c = pop["cost"]
c_tv = float(
    (c[1] + c[2]) / c[0]
)  # cost of BOTH truncated features for one triple, in full-e_ijk units
out = {
    "n": n,
    "N": N,
    "E": E,
    "no": pop["no"],
    "nv": pop["nv"],
    "cost": list(map(float, c)),
    "c_tv": c_tv,
    "R": R,
    "rows": [],
}
rng = np.random.default_rng(777 + sum(map(ord, str(n))))
t0 = time.time()
for f in fracs:
    for lab, semi, q, model, ft in ESTS:
        M = calibrate_M(q if lab != "uniform" else ones, f * N, semi)
        ms, ses, evs = [], [], []
        for r in range(R):
            if semi:
                m, se, ev, Ms = est_semi(pop, q, M, rng, model, ft)
            else:
                p = mixture(q) if lab != "uniform" else np.full(N, 1.0 / N)
                m, se, ev = (
                    est_plain(pop, p, M, rng)
                    if model is None
                    else est_cv(pop, p, M, rng, model, ft, 5)
                )
            ms.append(m)
            ses.append(se)
            evs.append(ev)
        ms, ses = np.array(ms), np.array(ses)
        err = ms - E
        tq = stats.t.ppf(0.975, M - 1)
        out["rows"].append(
            dict(
                frac=f,
                est=lab,
                M=int(M),
                evals=float(np.mean(evs)),
                bias=float(err.mean()),
                bias_se=float(err.std() / np.sqrt(R)),
                rmse=float(np.sqrt(np.mean(err**2))),
                sd=float(err.std()),
                mean_se=float(ses.mean()),
                cov_z=float(np.mean(np.abs(err) <= 1.96 * ses)),
                cov_t=float(np.mean(np.abs(err) <= tq * ses)),
                half_t=float(np.mean(tq * ses)),
                half_z=float(np.mean(1.96 * ses)),
                uses_tv=bool("tv" in lab),
            )
        )
    print(n, f, "done %.0fs" % (time.time() - t0), flush=True)
    json.dump(out, open("results/study_%s.json" % n, "w"))
