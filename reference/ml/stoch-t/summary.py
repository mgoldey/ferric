"""Compact scaling table: variance gain of the learned control variate over the best a-priori-importance-only estimator.
usage: summary.py n [n ...]   (reads results/study_<n>.json)"""

import json, sys, numpy as np

ns = sys.argv[1:]
BASE = [
    "uniform",
    "IS[mp2]",
    "IS[tv]",
    "semi IS[mp2]",
    "semi IS[tv]",
]  # no learned model
CV = [
    "IS[mp2]+krr(cheap)",
    "IS[tv]+krr(cheap+tv)",
    "semi IS[tv]+krr(cheap+tv)",
    "semi IS[tv]+lin(cheap+tv)",
]
print(
    "| system | N | c_tv | budget | var(semi IS[tv]) / var(IS[tv]+krr) | var(semi IS[tv]) / var(semi IS[tv]+krr) | var(IS[mp2]) / var(IS[mp2]+krr(cheap)) | var(best baseline) / var(best CV) | pooled coverage of the 95% t-CI, all CV estimators |"
)
print("|---|---|---|---|---|---|---|---|---|")
for n in ns:
    d = json.load(open("results/study_%s.json" % n))
    for f in sorted({r["frac"] for r in d["rows"]}):
        R = {r["est"]: r for r in d["rows"] if r["frac"] == f}
        v = lambda k: R[k]["sd"] ** 2
        allcv = [r for r in R.values() if "+" in r["est"]]
        best_b = min(BASE, key=v)
        best_c = min([k for k in R if "+" in k], key=v)
        print(
            "| (H2O)%s | %d | %.3f | %.0f%% | %.1f | %.1f | %.1f | %.1f (%s / %s) | %.3f |"
            % (
                n,
                d["N"],
                d["c_tv"],
                f * 100,
                v("semi IS[tv]") / v("IS[tv]+krr(cheap+tv)"),
                v("semi IS[tv]") / v("semi IS[tv]+krr(cheap+tv)"),
                v("IS[mp2]") / v("IS[mp2]+krr(cheap)"),
                v(best_b) / v(best_c),
                best_b,
                best_c,
                np.mean([r["cov_t"] for r in allcv]),
            )
        )
