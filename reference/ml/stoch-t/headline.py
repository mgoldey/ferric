"""Compact headline table at one budget across systems.  usage: headline.py FRAC n [n ...]"""

import json, sys

f = float(sys.argv[1])
ns = sys.argv[2:]
LABS = [
    "uniform",
    "IS[mp2]",
    "IS[tv]",
    "semi IS[tv]",
    "IS[mp2]+krr(cheap)",
    "IS[tv]+krr(cheap+tv)",
    "semi IS[tv]+lin(cheap+tv)",
    "semi IS[tv]+krr(cheap+tv)",
]
D = {n: json.load(open("results/study_%s.json" % n)) for n in ns}
print(
    "| estimator | "
    + " | ".join("(H2O)%s, N=%d" % (n.replace("_s2", " geom 2"), D[n]["N"]) for n in ns)
    + " |"
)
print("|---|" + "---|" * len(ns))
for l in LABS:
    cells = []
    for n in ns:
        r = next(
            (r for r in D[n]["rows"] if r["est"] == l and abs(r["frac"] - f) < 1e-9),
            None,
        )
        cells.append(
            "n/a"
            if r is None
            else "%.3f / %.3f / %.2f" % (r["rmse"] * 1e3, r["half_t"] * 1e3, r["cov_t"])
        )
    print("| %s | " % l + " | ".join(cells) + " |")
