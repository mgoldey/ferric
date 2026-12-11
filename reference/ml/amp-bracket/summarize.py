"""Print markdown tables from results_eval.json."""

import json, sys
from collections import defaultdict
import numpy as np

R = json.load(open(sys.argv[1]))
print("chosen:", R["chosen"])
groups = defaultdict(list)
for r in R["results"]:
    groups[(r["split"], r["mol"])].append(r)
names = list(R["results"][0]["starts"])


def q(x, p):
    x = [v for v in x if v is not None]
    return float(np.percentile(x, p)) if x else float("nan")


print("\n### J error vs RI-MP2 (uEh): mean |err| [max]; mean rel. amplitude error")
print("| set | n | " + " | ".join(names) + " |")
print("|---|---|" + "---|" * len(names))
for k, rs in groups.items():
    cells = []
    for nm in names:
        e = [abs(r["starts"][nm]["err"]) for r in rs]
        ra = np.mean([r["starts"][nm]["relamp"] for r in rs])
        cells.append(f"{np.mean(e):.1f} [{max(e):.1f}] ({100 * ra:.2f}%)")
    print(f"| {k[1]} ({k[0]}) | {len(rs)} | " + " | ".join(cells) + " |")
print(
    "\n### bracket width (uEh) mean [max] for each start: Dmin-bound | Lanczos P-bound | Gershgorin P-bound; containment"
)
for k, rs in groups.items():
    for nm in names:
        s = [r["starts"][nm] for r in rs]
        wd = [x["w_dmin"] for x in s]
        wl = [x["w_lanczos"] for x in s]
        wg = [x["w_gersh"] for x in s if x["w_gersh"] is not None]
        print(
            f"| {k[1]} | {nm} | {np.mean(wd):.1f} [{max(wd):.1f}] | {np.mean(wl):.1f} [{max(wl):.1f}] | "
            + (
                f"{np.mean(wg):.1f} [{max(wg):.1f}] ({len(wg)}/{len(s)})"
                if wg
                else "n/a"
            )
            + " |"
        )
viol = sum(
    1
    for r in R["results"]
    for x in r["starts"].values()
    if x["err"] < -1e-3 or x["err"] > x["w_dmin"] + 1e-3 and False
)
print("\nlambda_min(P^-1 F): Lanczos / Gershgorin per molecule (mean)")
for k, rs in groups.items():
    print(
        k,
        np.mean([r["lam_lanczos"] for r in rs]),
        np.mean([r["lam_gersh"] for r in rs]),
        "dmin",
        np.mean([r["dmin"] for r in rs]),
    )
print(
    "\n### gate: PCG iterations (F applications after the initial residual) to reach tolerance; median [max]; None=not within 40"
)
for k, rs in groups.items():
    for nm in names:
        parts = []
        for key in ("w_dmin100", "w_dmin20", "w_dmin10", "w_P10", "true10"):
            v = [r["gate"][nm][key] for r in rs]
            fail = sum(x is None for x in v)
            parts.append(
                f"{key}: {q(v, 50):.0f} [{q(v, 100):.0f}]"
                + (f" ({fail} fail)" if fail else "")
            )
        print(f"| {k[1]} | {nm} | " + " | ".join(parts) + " |")
# containment: error within [-width_dmin, 0]
bad = 0
tot = 0
badP = 0
for r in R["results"]:
    for x in r["starts"].values():
        tot += 1
        if not (0 - 1e-6 <= x["err"] <= x["w_dmin"] + 1e-6):
            bad += 1
        if not (0 - 1e-6 <= x["err"] <= x["w_lanczos"] + 1e-6):
            badP += 1
print("containment (J>=E and E>=J-w) violations: dmin", bad, "lanczos", badP, "of", tot)

print("\nwidth/err ratio (Dmin bound), mean over geoms, ML starts")
for k, rs in groups.items():
    for nm in names:
        if nm.startswith("ml") and nm != "ml1":
            print(
                k[1],
                nm,
                round(
                    np.mean(
                        [
                            r["starts"][nm]["w_dmin"] / abs(r["starts"][nm]["err"])
                            for r in rs
                        ]
                    ),
                    2,
                ),
                "P-bound",
                round(
                    np.mean(
                        [
                            r["starts"][nm]["w_lanczos"] / abs(r["starts"][nm]["err"])
                            for r in rs
                        ]
                    ),
                    2,
                ),
            )
