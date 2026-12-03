"""Chemical-space shift: fit + calibrate on a source set S, test on held-out source molecules (ID) and on the
shifted set T.  Writes results/shift.json and results/tables_shift.md"""

import json, pickle, os
import numpy as np
from cp_lib import boot_mean_ci
import mol_level as ML
import run_fits

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
S = pickle.load(open(f"{OUT}/fits_shift.pkl", "rb"))  # nosec B301 (our own git-ignored fit cache)
DESC = {
    "element": "shift T = molecules with Li/B/F (LiH, LiF, BH3, HF, F2, CH3F); source never has them",
    "size": "shift T = the 7 largest molecules (>=36 valence pairs); source <=28",
    "unsat": "shift T = 13 molecules with multiple bonds; source = saturated/lone-pair molecules only",
}
METHODS = ["abs", "norm", "rel", "npair", "cqr"]
res = {}
for name, splits in S.items():
    acc = {g: {m: dict(cov=[], w=[], mol=[]) for m in METHODS} for g in ("id", "shift")}
    mae = {"id": [], "shift": []}
    pair = {g: dict(cov=[], mol=[]) for g in ("id", "shift")}
    for s in splits:
        P = s["pred"]
        tr, ca = [[P[n] for n in s[k]] for k in ("train", "cal")]
        for g, names in (("id", s["idtest"]), ("shift", s["shifted"])):
            if not names:
                continue
            te = [P[n] for n in names]
            iv, tte = ML.mol_intervals(tr, ca, te)
            mae[g] += [abs(t["err"]) for t in tte]
            for m in METHODS:
                for n, t, v in zip(names, tte, iv[m]):
                    c, wc, *_ = ML.cover(v, t["Etrue"])
                    a = acc[g][m]
                    a["cov"].append(c)
                    a["w"].append(wc)
                    a["mol"].append(n)
            pv = ML.pair_intervals(tr, ca, te)["abs"]
            for n, r in zip(names, pv):
                pair[g]["cov"].append(r["covered"].mean())
                pair[g]["mol"].append(n)
    res[name] = dict(
        desc=DESC[name],
        n_train=len(splits[0]["train"]),
        n_cal=len(splits[0]["cal"]),
        n_shifted=len(splits[0]["shifted"]),
        n_id_test=len(splits[0]["idtest"]),
    )
    for g in ("id", "shift"):
        if not mae[g]:
            continue
        M = float(np.mean(mae[g]))
        r = res[name][g] = dict(mae_mEh=1e3 * M)
        for m in METHODS:
            a = acc[g][m]
            cov = np.array(a["cov"], float)
            mol = np.array(a["mol"])
            w = np.array(a["w"])
            pm = [cov[mol == n].mean() for n in np.unique(mol)]
            lo, hi = boot_mean_ci(pm)
            r[m] = dict(
                coverage=float(cov.mean()),
                ci_mol_bootstrap=[lo, hi],
                median_width_mEh=1e3 * float(np.median(w)),
                width_over_mae=float(np.median(w) / M),
                halfwidth_over_mae=float(np.median(w) / 2 / M),
            )
        pc = np.array(pair[g]["cov"])
        pm_ = np.array(pair[g]["mol"])
        r["pair_abs_coverage"] = float(pc.mean())
        r["pair_abs_ci_mol_bootstrap"] = list(
            boot_mean_ci([pc[pm_ == n].mean() for n in np.unique(pm_)])
        )
    a = acc["shift"]["abs"]
    cov = np.array(a["cov"], float)
    mol = np.array(a["mol"])
    res[name]["per_shifted_mol_cov_abs"] = {
        n: float(cov[mol == n].mean()) for n in sorted(set(mol))
    }
json.dump(res, open(f"{OUT}/shift.json", "w"), indent=1)
f = lambda c: f"{100 * c:.1f}"
L = [
    f"## Chemical-space shift ({run_fits.R_SHIFT} random train/cal splits per scenario), alpha=0.10, model ours_full\n",
    "| scenario (train/cal/#ID-test/#shifted) | test set | MAE mEh | method | coverage % | 95% CI (mol bootstrap) | median full width mEh | width/MAE | half-width/MAE |",
    "|---|---|---|---|---|---|---|---|---|",
]
for name, r in res.items():
    for g in ("id", "shift"):
        if g not in r:
            continue
        for m in METHODS:
            x = r[g][m]
            L.append(
                f"| {name} ({r['n_train']}/{r['n_cal']}/{r['n_id_test']}/{r['n_shifted']}) | {'in-distribution' if g == 'id' else 'SHIFTED'} | {r[g]['mae_mEh']:.2f} | {m} | "
                f"{f(x['coverage'])} | [{f(x['ci_mol_bootstrap'][0])}, {f(x['ci_mol_bootstrap'][1])}] | {x['median_width_mEh']:.2f} | {x['width_over_mae']:.2f} | {x['halfwidth_over_mae']:.2f} |"
            )
L += [
    "",
    "Pair-level (pooled split conformal, abs) coverage:",
    "",
    "| scenario | ID | shifted |",
    "|---|---|---|",
]
for name, r in res.items():
    L.append(
        f"| {name} | {f(r['id']['pair_abs_coverage']) if 'id' in r else 'n/a'} | {f(r['shift']['pair_abs_coverage'])} [{f(r['shift']['pair_abs_ci_mol_bootstrap'][0])}, {f(r['shift']['pair_abs_ci_mol_bootstrap'][1])}] |"
    )
L += ["", "Per-shifted-molecule coverage (molecule-level abs):", ""]
for n, r in res.items():
    L.append(
        f"* {n}: "
        + ", ".join(
            f"{k} {100 * v:.0f}%" for k, v in r["per_shifted_mol_cov_abs"].items()
        )
    )
open(f"{OUT}/tables_shift.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
