"""Main experiment: R random splits (train 14 / cal 9 / test 8 molecules), molecule- and pair-level conformal.
Writes results/main.json and results/tables_main.md"""

import json, pickle, os
import numpy as np
from cp_lib import cp_ci, boot_mean_ci
import mol_level as ML

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
splits = pickle.load(open(f"{OUT}/fits_main.pkl", "rb"))  # nosec B301 (our own git-ignored fit cache)
R = len(splits)
METHODS = ["naive", "abs", "norm", "rel", "npair", "cqr"]
res = {}
for model in ("ours_full", "B1_global_scale"):
    acc = {
        m: dict(cov=[], clipcov=[], w=[], wclip=[], clipped=[], mol=[]) for m in METHODS
    }
    mae = []
    for s in splits:
        P = s["pred"]
        tr, ca, te = [[P[n] for n in s[k]] for k in ("train", "cal", "test")]
        iv, tte = ML.mol_intervals(tr, ca, te, model)
        mae += [abs(t["err"]) for t in tte]
        for m in METHODS:
            for n, t, v in zip(s["test"], tte, iv[m]):
                c, wc, w, clipped = ML.cover(v, t["Etrue"], True)
                c0 = ML.cover(v, t["Etrue"], False)[0]
                a = acc[m]
                a["cov"].append(c0)
                a["clipcov"].append(c)
                a["w"].append(w)
                a["wclip"].append(wc)
                a["clipped"].append(clipped)
                a["mol"].append(n)
    MAE = float(np.mean(mae))
    res[model] = dict(mae_mEh=1e3 * MAE, n_test=len(mae))
    for m in METHODS:
        a = acc[m]
        mol = np.array(a["mol"])
        cov = np.array(a["clipcov"], float)
        w = np.array(a["wclip"])
        wu = np.array(a["w"])
        per_mol = {n: cov[mol == n].mean() for n in np.unique(mol)}
        lo, hi = boot_mean_ci(list(per_mol.values()))
        k, n = int(cov.sum()), len(cov)
        cl, ch = cp_ci(k, n)
        # per-split coverage dispersion (8 test molecules each)
        res[model][m] = dict(
            coverage=float(cov.mean()),
            coverage_noclip=float(np.mean(a["cov"])),
            ci_mol_bootstrap=[lo, hi],
            ci_cp_pooled_naive=[cl, ch],
            median_width_mEh=1e3 * float(np.median(w)),
            median_width_noclip_mEh=1e3 * float(np.median(wu)),
            halfwidth_over_mae=float(np.median(w) / 2 / MAE),
            width_over_mae=float(np.median(w) / MAE),
            width_over_mae_noclip=float(np.median(wu) / MAE),
            frac_clipped=float(np.mean(a["clipped"])),
            per_mol_cov_min=float(min(per_mol.values())),
            per_mol_cov_p10=float(np.quantile(list(per_mol.values()), 0.1)),
            per_split_cov_sd=float(np.std(cov.reshape(R, -1).mean(1))),
            binom_sd_if_indep=float(np.sqrt(0.09 / 8)),
        )
    res[model]["_per_mol_cov_norm"] = {
        n: float(
            np.mean(
                np.array(acc["norm"]["clipcov"], float)[
                    np.array(acc["norm"]["mol"]) == n
                ]
            )
        )
        for n in sorted(set(acc["norm"]["mol"]))
    }

# ---------------------------------------------------------------- pair level (ours_full)
PM = ["abs", "norm", "mond_diag", "mond_het"]
pres = {}
acc = {
    m: dict(
        cov=[],
        w=[],
        hw=[],
        ae=[],
        mol=[],
        mcov=[],
        sum_cov=[],
        ssq_cov=[],
        sum_w=[],
        ssq_w=[],
    )
    for m in PM
}
for s in splits:
    P = s["pred"]
    tr, ca, te = [[P[n] for n in s[k]] for k in ("train", "cal", "test")]
    iv = ML.pair_intervals(tr, ca, te)
    for m in PM:
        a = acc[m]
        for n, r in zip(s["test"], iv[m]):
            a["cov"] += list(r["covered"])
            a["w"] += list(r["width"])
            a["ae"] += list(r["abs_err"])
            a["mcov"].append(r["covered"].mean())
            a["mol"].append(n)
            # molecule total from summed pair half-widths (triangle) and root-sum-square (assumes independence)
            et = abs(r["err_tot"])
            a["sum_cov"].append(et <= r["hw_sum"])
            a["ssq_cov"].append(et <= r["hw_ssq"])
            a["sum_w"].append(2 * r["hw_sum"])
            a["ssq_w"].append(2 * r["hw_ssq"])
for m in PM:
    a = acc[m]
    cov = np.array(a["cov"], float)
    mc = np.array(a["mcov"])
    mol = np.array(a["mol"])
    per_mol = {n: mc[mol == n].mean() for n in np.unique(mol)}
    lo, hi = boot_mean_ci(list(per_mol.values()))
    cl, ch = cp_ci(int(cov.sum()), len(cov))
    pres[m] = dict(
        pair_coverage=float(cov.mean()),
        ci_mol_bootstrap=[lo, hi],
        ci_cp_pooled_naive=[cl, ch],
        median_width_mEh=1e3 * float(np.median(a["w"])),
        pair_mae_mEh=1e3 * float(np.mean(a["ae"])),
        width_over_mae=float(np.median(a["w"]) / np.mean(a["ae"])),
        frac_mols_cov_lt_80=float(np.mean(mc < 0.8)),
        frac_mols_cov_lt_50=float(np.mean(mc < 0.5)),
        mol_cov_sd=float(mc.std()),
        summed_halfwidth_mol_coverage=float(np.mean(a["sum_cov"])),
        summed_halfwidth_mol_width_mEh=1e3 * float(np.median(a["sum_w"])),
        rss_halfwidth_mol_coverage=float(np.mean(a["ssq_cov"])),
        rss_halfwidth_mol_width_mEh=1e3 * float(np.median(a["ssq_w"])),
    )
res["pair_ours_full"] = pres
json.dump(res, open(f"{OUT}/main.json", "w"), indent=1)

# ---------------------------------------------------------------- tables
f = lambda c: f"{100 * c:.1f}"
L = [
    f"## Molecule level, valence correlation energy, {R} random splits (14 train / 9 cal / 8 test), alpha=0.10\n"
]
for model in ("ours_full", "B1_global_scale"):
    r = res[model]
    L += [
        f"### model: {model}   (test MAE {r['mae_mEh']:.2f} mEh over {r['n_test']} test-molecule draws)\n",
        "| method | coverage % | 95% CI (molecule bootstrap) | 95% CI (pooled CP, optimistic) | median full width mEh | width/MAE | half-width/MAE | clipped by E<=E_DZ | worst-molecule cov % |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in METHODS:
        x = r[m]
        L.append(
            f"| {m} | {f(x['coverage'])} | [{f(x['ci_mol_bootstrap'][0])}, {f(x['ci_mol_bootstrap'][1])}] | "
            f"[{f(x['ci_cp_pooled_naive'][0])}, {f(x['ci_cp_pooled_naive'][1])}] | {x['median_width_mEh']:.2f} | "
            f"{x['width_over_mae']:.2f} | {x['halfwidth_over_mae']:.2f} | {f(x['frac_clipped'])}% | {f(x['per_mol_cov_min'])} |"
        )
    L.append("")
L += [
    "## Pair level (valence pairs), ours_full\n",
    "| method | pair coverage % | 95% CI (mol bootstrap) | median width mEh | pair MAE mEh | width/MAE | molecules with pair-cov<80% | <50% | summed half-widths -> mol cov % (width mEh) | RSS half-widths -> mol cov % (width mEh) |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for m in PM:
    x = pres[m]
    L.append(
        f"| {m} | {f(x['pair_coverage'])} | [{f(x['ci_mol_bootstrap'][0])}, {f(x['ci_mol_bootstrap'][1])}] | {x['median_width_mEh']:.3f} | "
        f"{x['pair_mae_mEh']:.3f} | {x['width_over_mae']:.2f} | {f(x['frac_mols_cov_lt_80'])}% | {f(x['frac_mols_cov_lt_50'])}% | "
        f"{f(x['summed_halfwidth_mol_coverage'])} ({x['summed_halfwidth_mol_width_mEh']:.1f}) | {f(x['rss_halfwidth_mol_coverage'])} ({x['rss_halfwidth_mol_width_mEh']:.1f}) |"
    )
open(f"{OUT}/tables_main.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
