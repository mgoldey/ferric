"""Print the tables used in the README from results/main.json."""

import json, numpy as np

r = json.load(open("results/main.json"))
rows = r["rows"]
M = ["CCSD", "CCSD(T)", "DCSD", "global", "functional"]
print("beta_global", np.round(r["beta_global"], 4), "weights", None)
import family as F

print(
    "class weights (ladder,occ,vir,rd,rx) global:",
    np.round(F.weights(r["beta_global"]), 3),
)
print(
    "functional beta",
    np.round(r["beta_func"], 3),
    "gamma",
    np.round(r["gamma_func"], 3),
    "s0",
    r["s0"],
    "CV",
    r["cv_functional"],
)


def mae(sel, label):
    print(f"{label:34s}" + "".join(f"{m:>12s}" for m in M))
    out = []
    for m in M:
        v = [abs(x[m]) for x in sel if x[m] is not None]
        out.append((np.mean(v) if v else np.nan, len(sel) - len(v)))
    print(f"{'  MAE mEh (nonconv)':34s}" + "".join(f"{a:8.2f}({b})" for a, b in out))


tr = [x for x in rows if x["group"] == "train"]
te = [x for x in rows if x["group"] == "test"]
mae(tr, "train")
mae(te, "test all")
mae([x for x in te if x["name"] != "C2"], "test excl. C2")
mae([x for x in te if x["name"] in ("H2O", "N2")], "test pts of H2O/N2 curves")
print("\nper-point errors mEh (None = not converged)")
for x in rows:
    print(
        f"{x['name']:4s}{x['f']:5.2f} {x['group']:5s}"
        + "".join(f"{'FAIL' if x[m] is None else format(x[m], '.2f'):>10s}" for m in M)
    )
print("\nNPE (max-min error over the whole curve, train+test points) mEh")
for n, d in r["npe"].items():
    print(
        f"{n:4s}"
        + "".join(f"{'n/a' if d[m] is None else format(d[m], '.2f'):>10s}" for m in M)
    )
