"""Jackknife+ (exact, nested) molecule-level intervals on all 31 molecules, plus reaction-energy intervals.
Needs results/fits_jack.pkl.  Writes results/jack.json and results/tables_jack.md"""

import json, pickle, os, itertools, math
import numpy as np
from cp_lib import cp_ci, cq, boot_mean_ci
import base, geoms

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
J = pickle.load(open(f"{OUT}/fits_jack.pkl", "rb"))  # nosec B301 (our own git-ignored fit cache)
MOLS = base.MOLS
MODEL = "ours_full"
ALPHA = 0.10
key = lambda *ms: tuple(sorted(ms, key=MOLS.index))


def T(rec, model=MODEL):
    p = (rec["e_dz"] + rec["delta_" + model]).sum()
    return dict(
        pred=p,
        true=rec["e_cbs"].sum(),
        edz=rec["e_dz"].sum(),
        dhat=rec["delta_" + model].sum(),
    )


# --- LOMO errors (model never saw the molecule) ------------------------------------------------
lomo = {m: T(J[(m,)][m]) for m in MOLS}
err = {m: lomo[m]["pred"] - lomo[m]["true"] for m in MOLS}
mae = np.mean([abs(e) for e in err.values()])
res = {"lomo_mae_mEh": 1e3 * mae}


# --- jackknife+ (abs and normalized) -------------------------------------------------------------
def jplus(j, norm):
    lo_v, hi_v = [], []
    for i in MOLS:
        if i == j:
            continue
        r = J[key(i, j)]
        ti, tj = T(r[i]), T(r[j])
        Ri = abs(ti["pred"] - ti["true"])
        if norm:
            eps = 0.1 * np.median(
                [abs(T(r[m])["dhat"]) for m in MOLS if m not in (i, j)]
            )
            Ri = Ri / (abs(ti["dhat"]) + eps) * (abs(tj["dhat"]) + eps)
        lo_v.append(tj["pred"] - Ri)
        hi_v.append(tj["pred"] + Ri)
    n = len(lo_v)
    kl = max(math.floor(ALPHA * (n + 1)), 1)
    kh = math.ceil((1 - ALPHA) * (n + 1))
    lo = np.sort(lo_v)[kl - 1]
    hi = np.sort(hi_v)[min(kh, n) - 1]
    return lo, hi


rows = {}
for norm in (False, True):
    nm = "jackplus_norm" if norm else "jackplus_abs"
    cov, w, wc, clipped = [], [], [], 0
    for j in MOLS:
        lo, hi = jplus(j, norm)
        ub = lomo[j]["edz"]
        h = min(hi, ub)
        clipped += h < hi
        cov.append(lo <= lomo[j]["true"] <= h)
        w.append(hi - lo)
        wc.append(h - lo)
    k = int(sum(cov))
    rows[nm] = dict(
        covered=k,
        n=len(cov),
        coverage=k / len(cov),
        cp_ci=cp_ci(k, len(cov)),
        median_width_mEh=1e3 * float(np.median(wc)),
        width_over_mae=float(np.median(wc) / mae),
        halfwidth_over_mae=float(np.median(wc) / 2 / mae),
        n_clipped=int(clipped),
        uncovered=[m for m, c in zip(MOLS, cov) if not c],
    )
# naive LOMO-calibrated (other molecules' LOMO residuals, not nested): not a guarantee, a cross-check
cov, wc = [], []
for j in MOLS:
    q = cq([abs(err[i]) for i in MOLS if i != j], ALPHA)
    lo, hi = lomo[j]["pred"] - q, min(lomo[j]["pred"] + q, lomo[j]["edz"])
    cov.append(lo <= lomo[j]["true"] <= hi)
    wc.append(hi - lo)
k = int(sum(cov))
rows["lomo_abs_naive"] = dict(
    covered=k,
    n=31,
    coverage=k / 31,
    cp_ci=cp_ci(k, 31),
    median_width_mEh=1e3 * float(np.median(wc)),
    width_over_mae=float(np.median(wc) / mae),
    halfwidth_over_mae=float(np.median(wc) / 2 / mae),
    uncovered=[m for m, c in zip(MOLS, cov) if not c],
)
res["molecule_jackknife"] = rows

# --- reactions -------------------------------------------------------------------------------------
ELS = ["H", "Li", "B", "C", "N", "O", "F"]
comp = {m: np.array([list(base.D[m]["symbols"]).count(e) for e in ELS]) for m in MOLS}
sets = [(m,) for m in MOLS] + list(itertools.combinations(MOLS, 2))
side = {}  # composition -> list of {species: coef}
for S in sets:
    for cs in itertools.product((1, 2, 3), repeat=len(S)):
        c = tuple(sum(ci * comp[m] for ci, m in zip(cs, S)))
        side.setdefault(c, []).append(dict(zip(S, cs)))
rxns = []
for c, L in side.items():
    for a, b in itertools.combinations(L, 2):
        if set(a) & set(b):
            continue
        rxns.append({**{m: -v for m, v in a.items()}, **b})
res["n_enumerated_reactions"] = len(rxns)
# every unordered side pair listed once; the error of the reverse reaction is -err, handled by |.|


def rerr(r):
    return sum(v * err[m] for m, v in r.items())


def rsig(r):
    return sum(abs(v) * abs(lomo[m]["dhat"]) for m, v in r.items())


rng = np.random.default_rng(7)
eps_r = 0.1 * np.median([rsig(r) for r in rxns])
out = {
    "abs": dict(cov=[], w=[], mae=[], n=[]),
    "norm": dict(cov=[], w=[], mae=[], n=[]),
}
for _ in range(500):
    p = rng.permutation(len(MOLS))
    cal = {MOLS[i] for i in p[:15]}
    test = {MOLS[i] for i in p[15:]}
    rc = [r for r in rxns if set(r) <= cal]
    rt = [r for r in rxns if set(r) <= test]
    if len(rc) < 20 or len(rt) < 5:
        continue
    for nm in out:
        f = (lambda r: 1.0) if nm == "abs" else (lambda r: rsig(r) + eps_r)
        q = cq([abs(rerr(r)) / f(r) for r in rc])
        out[nm]["cov"].append(np.mean([abs(rerr(r)) <= q * f(r) for r in rt]))
        out[nm]["w"].append(np.median([2 * q * f(r) for r in rt]))
        out[nm]["mae"].append(np.mean([abs(rerr(r)) for r in rt]))
        out[nm]["n"].append((len(rc), len(rt)))
res["reaction_split_enumerated"] = {
    nm: dict(
        n_splits=len(v["cov"]),
        coverage_mean=float(np.mean(v["cov"])),
        coverage_sd_over_splits=float(np.std(v["cov"])),
        coverage_p05_p95=[float(x) for x in np.quantile(v["cov"], [0.05, 0.95])],
        median_width_mEh=1e3 * float(np.median(v["w"])),
        mae_mEh=1e3 * float(np.mean(v["mae"])),
        width_over_mae=float(np.median(v["w"]) / np.mean(v["mae"])),
        mean_n_cal_test=[float(x) for x in np.mean(v["n"], 0)],
    )
    for nm, v in out.items()
}

# documented 11 reactions: leave-one-reaction-out + propagation of molecule intervals
doc = geoms.REACTIONS
errs = np.array([abs(rerr(dict(st))) for _, st in doc])
loo_cov = []
loo_w = []
for i in range(len(doc)):
    q = cq(np.delete(errs, i))
    loo_cov.append(errs[i] <= q)
    loo_w.append(2 * q)
k = int(sum(loo_cov))
# propagation: sum |nu| * q_mol with q_mol = conformal quantile of the other molecules' LOMO |err| (31 mol, n=30 -> 28th)
qm = cq([abs(e) for e in err.values()])
prop = [sum(abs(v) for v in st.values()) * qm for _, st in doc]
pk = int(sum(errs[i] <= prop[i] for i in range(len(doc))))
raw_mae = np.mean(
    [
        abs(sum(v * (lomo[m]["edz"] - lomo[m]["true"]) for m, v in st.items()))
        for _, st in doc
    ]
)
res["documented_reactions"] = dict(
    n=len(doc),
    lomo_mae_mEh=1e3 * float(errs.mean()),
    raw_dz_mae_mEh=1e3 * float(raw_mae),
    loo_reaction_covered=k,
    loo_reaction_cp_ci=cp_ci(k, len(doc)),
    loo_reaction_median_width_mEh=1e3 * float(np.median(loo_w)),
    loo_reaction_width_over_mae=float(np.median(loo_w) / errs.mean()),
    propagated_covered=pk,
    propagated_cp_ci=cp_ci(pk, len(doc)),
    propagated_median_width_mEh=1e3 * 2 * float(np.median(prop)),
    propagated_width_over_mae=float(2 * np.median(prop) / errs.mean()),
    per_reaction=[
        dict(name=n, err_mEh=1e3 * float(e), prop_halfwidth_mEh=1e3 * float(h))
        for (n, _), e, h in zip(doc, errs, prop)
    ],
)
json.dump(res, open(f"{OUT}/jack.json", "w"), indent=1, default=float)

L = [
    f"## Exact nested jackknife+ over all 31 molecules (each test molecule: 30 leave-two-out fits), alpha=0.10\n",
    f"LOMO MAE (molecule never seen) = {res['lomo_mae_mEh']:.2f} mEh\n",
    "| method | covered | coverage % | 95% CP CI | median full width mEh | width/MAE | half-width/MAE | uncovered |",
    "|---|---|---|---|---|---|---|---|",
]
for nm, x in rows.items():
    L.append(
        f"| {nm} | {x['covered']}/{x['n']} | {100 * x['coverage']:.1f} | [{100 * x['cp_ci'][0]:.1f}, {100 * x['cp_ci'][1]:.1f}] | "
        f"{x['median_width_mEh']:.2f} | {x['width_over_mae']:.2f} | {x['halfwidth_over_mae']:.2f} | {', '.join(x['uncovered'])} |"
    )
L += [
    "",
    f"## Reactions ({len(rxns)} enumerated balanced reactions, <=2 species per side, coefficients 1..3; LOMO errors)\n",
    "Molecule-disjoint split: cal reactions have every species in a random 15-molecule half, test reactions every species in the other 16.\n",
    "| method | splits | coverage mean % | sd over splits | 5-95% of split coverage | median full width mEh | MAE mEh | width/MAE | mean #cal / #test rxns |",
    "|---|---|---|---|---|---|---|---|---|",
]
for nm, x in res["reaction_split_enumerated"].items():
    L.append(
        f"| {nm} | {x['n_splits']} | {100 * x['coverage_mean']:.1f} | {100 * x['coverage_sd_over_splits']:.1f} | [{100 * x['coverage_p05_p95'][0]:.1f}, {100 * x['coverage_p05_p95'][1]:.1f}] | "
        f"{x['median_width_mEh']:.2f} | {x['mae_mEh']:.2f} | {x['width_over_mae']:.2f} | {x['mean_n_cal_test'][0]:.0f} / {x['mean_n_cal_test'][1]:.0f} |"
    )
d = res["documented_reactions"]
L += [
    "",
    "## The 11 documented reactions (LOMO predictions)\n",
    f"LOMO reaction MAE {d['lomo_mae_mEh']:.2f} mEh (raw DZ {d['raw_dz_mae_mEh']:.2f}).\n",
    "| method | covered | 95% CP CI | median full width mEh | width/MAE |",
    "|---|---|---|---|---|",
    f"| leave-one-reaction-out split conformal (n=10 -> max) | {d['loo_reaction_covered']}/11 | [{100 * d['loo_reaction_cp_ci'][0]:.0f}, {100 * d['loo_reaction_cp_ci'][1]:.0f}] | {d['loo_reaction_median_width_mEh']:.2f} | {d['loo_reaction_width_over_mae']:.2f} |",
    f"| propagated molecule half-widths (sum |nu| q_mol) | {d['propagated_covered']}/11 | [{100 * d['propagated_cp_ci'][0]:.0f}, {100 * d['propagated_cp_ci'][1]:.0f}] | {d['propagated_median_width_mEh']:.2f} | {d['propagated_width_over_mae']:.2f} |",
]
open(f"{OUT}/tables_jack.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
