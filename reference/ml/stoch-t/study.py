"""Variance / coverage study.  usage: study.py n [R]   -> results/study_<n>.json
Population = all non-trivial unique triples (i<=j<=k, not i=j=k) of a water cluster; y_t = w_t e_t is exact (cached).
Every estimator is the unbiased one defined in stt_est.py; 'frac' = expected number of triples evaluated / N."""

import numpy as np, sys, json, time, os
from stt_est import *

n = int(sys.argv[1])
R = int(sys.argv[2]) if len(sys.argv) > 2 else 300
pop = load(n)
N = pop["N"]
E = pop["E"]
os.makedirs("results", exist_ok=True)
fracs = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7]
P = pop["prox"]
ones = np.ones(N)
# (label, family, proxy, model, features)
ESTS = [
    ("uniform", "poi", ones, None, "tv"),
    ("IS[mp2]", "poi", P["mp2"], None, "tv"),
    ("IS[tv]", "poi", P["tv"], None, "tv"),
    ("IS[mp2]+lin(cheap)", "poi", P["mp2"], "lin", "cheap"),
    ("IS[mp2]+krr(cheap)", "poi", P["mp2"], "krr", "cheap"),
    ("IS[mp2]+lin(cheap+tv)", "poi", P["mp2"], "lin", "tv"),
    ("IS[tv]+lin(tv only)", "poi", P["tv"], "lin", "tv2"),
    ("IS[tv]+lin(cheap+tv)", "poi", P["tv"], "lin", "tv"),
    ("IS[tv]+krr(cheap+tv)", "poi", P["tv"], "krr", "tv"),
    ("IS[tv]+lin(cheap, no tv)", "poi", P["tv"], "lin", "cheap"),
    ("wr uniform", "wr", ones, None, "tv"),
    ("wr IS[tv]", "wr", P["tv"], None, "tv"),
    ("wr IS[tv]+lin(cheap+tv)", "wr", P["tv"], "lin", "tv"),
    ("wr IS[tv]+krr(cheap+tv)", "wr", P["tv"], "krr", "tv"),
    ("wr adaptive IS[mp2]->|krr|", "ad", P["mp2"], "krr", "tv"),
]
out = {
    "n": n,
    "N": N,
    "E": E,
    "no": pop["no"],
    "nv": pop["nv"],
    "cost": list(map(float, pop["cost"])),
    "R": R,
    "rows": [],
}
rng = np.random.default_rng(12345 + n)
t0 = time.time()
for f in fracs:
    for lab, fam, q, model, ft in ESTS:
        ms, ses, evs, dfs = [], [], [], []
        for r in range(R):
            if fam == "poi":
                m, se, ev, nst = est_poisson(pop, q, f * N, rng, model, ft)
                df = max(nst - 1, 1)
            else:
                M = max(int(round(f * N)), 8)
                pw = mixture(q) if lab != "wr uniform" else np.full(N, 1.0 / N)
                if fam == "wr":
                    m, se, ev = (
                        est_plain(pop, pw, M, rng)
                        if model is None
                        else est_cv(pop, pw, M, rng, model, ft)
                    )
                else:
                    m, se, ev = est_adaptive(pop, pw, M, rng, model, ft)
                df = M - 1
            ms.append(m)
            ses.append(se)
            evs.append(ev)
            dfs.append(df)
        ms, ses, dfs = np.array(ms), np.array(ses), np.array(dfs)
        err = ms - E
        tq = stats.t.ppf(0.975, dfs)
        out["rows"].append(
            dict(
                frac=f,
                est=lab,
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
            )
        )
    print(n, f, "done %.0fs" % (time.time() - t0), flush=True)
    json.dump(out, open("results/study_%d.json" % n, "w"))
