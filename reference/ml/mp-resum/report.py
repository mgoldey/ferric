"""Turn results/results.json (+ robustness.json) into markdown tables (results/tables.md)."""

import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results/results.json")))
RB = json.load(open(os.path.join(HERE, "results/robustness.json")))
S = R["summary"]
out = []
w = out.append

L3, L4 = (
    "LEARNED pole-removal MP3 (end-to-end)",
    "LEARNED pole-removal MP4 (end-to-end)",
)
MAIN = [
    ("MP2", "MP2"),
    ("MP2.5", "MP2.5"),
    ("MP3", "MP3"),
    ("Pade[0/1](E2,E3)", "[0/1] Pade (geometric, MP3 data)"),
    ("kMP2(k=1.1)", "kappa-MP2, kappa=1.1"),
    ("kMP2(k=6.00 fit)", "kappa-MP2, kappa fitted on train (hit grid edge = MP2)"),
    ("ABL scaled MP2 (global c)", "scaled MP2, one global c"),
    ("ABL scaled MP3 (global w, no descriptors)", "scaled MP3, one global w"),
    ("ABL pole-removal MP3, only E3/E2", "pole-removal MP3, only E3/E2 feature"),
    (L3, "**learned pole-removal MP3 (E2,E3 + descriptors)**"),
    ("MP4", "MP4"),
    ("Pade[1/1](E2-E4)", "[1/1] Pade (MP4 data)"),
    ("QuadApprox(E0-E4)", "Goodson-style quadratic approximant (E0-E4)"),
    (L4, "**learned pole-removal MP4**"),
]
w("### T1. Errors vs FCI (mEh), by subset\n")
for sub in (
    "held-out all",
    "held-out equilibrium",
    "held-out stretched",
    "ALL out-of-fold (LOMO)",
):
    d = S[sub]
    base = d["MP2.5"]
    w(f"**{sub}** (n={d['_n']})\n")
    w("| method | MAE | median | RMS | max | MAE / MP2.5 MAE | median / MP2.5 median |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for k, lab in MAIN:
        key = (
            k
            if sub != "ALL out-of-fold (LOMO)"
            or not (k in (L3, L4) or k.startswith("ABL"))
            else (
                "CV "
                + (
                    "pole-removal MP3"
                    if k == L3
                    else "pole-removal MP4"
                    if k == L4
                    else k
                )
            )
        )
        if sub == "ALL out-of-fold (LOMO)" and k.startswith("kMP2(k=6"):
            key = "CV kMP2 (k refit per fold)"
        v = d.get(key)
        if v is None:
            continue
        w(
            f"| {lab} | {v['mae']:.1f} | {v['med']:.1f} | {v['rms']:.1f} | {v['mx']:.0f} | {v['mae'] / base['mae']:.2f} | {v['med'] / base['med']:.2f} |"
        )
    w("")
w("### T2. Split by the sign of E3/E2 (observable at MP3 level)\n")
for sub in (
    "held-out, E3/E2>0 (same-sign)",
    "held-out, E3/E2<0 (oscillating)",
    "ALL LOMO, E3/E2>0",
    "ALL LOMO, E3/E2<0",
):
    d = S[sub]
    base = d["MP2.5"]
    w(f"**{sub}** (n={d['_n']})\n")
    w("| method | MAE | median | max | MAE / MP2.5 MAE |")
    w("|---|---:|---:|---:|---:|")
    for k, lab in MAIN:
        key = k
        if sub.startswith("ALL LOMO") and (k in (L3, L4) or k.startswith("ABL")):
            key = "CV " + (
                "pole-removal MP3" if k == L3 else "pole-removal MP4" if k == L4 else k
            )
        v = d.get(key)
        if v is None:
            continue
        w(
            f"| {lab} | {v['mae']:.1f} | {v['med']:.1f} | {v['mx']:.0f} | {v['mae'] / base['mae']:.2f} |"
        )
    w("")
w("### T3. Ablations / two-stage variant (held-out, fixed split)\n")
w("| variant | MAE | median | max | MAE / MP2.5 MAE |")
w("|---|---:|---:|---:|---:|")
d = S["held-out all"]
for k in (
    "ABL scaled MP2 (global c)",
    "ABL scaled MP3 (global w, no descriptors)",
    "ABL pole-removal MP3, only E3/E2",
    "ABL pole-removal MP3, only gap+t2 (no series ratio)",
    L3,
    "series-pole rho (MP3, from 20 orders)",
    "LEARNED pole-removal MP3 (two-stage: predicted Re(1/s))",
    "ABL scaled MP4 (global rho, no descriptors)",
    L4,
    "LEARNED pole-removal MP4 (two-stage: predicted Re(1/s))",
):
    v = d[k]
    w(
        f"| {k} | {v['mae']:.1f} | {v['med']:.1f} | {v['mx']:.0f} | {v['mae'] / d['MP2.5']['mae']:.2f} |"
    )
w("")
rs = RB["random_splits"]
q = lambda a: np.percentile(a, [10, 50, 90])
w("### T4. Robustness\n")
w(
    f"* 40 random molecule-level splits (1/3 held out): learned-MP3 MAE / MP2.5 MAE, p10/p50/p90 = "
    f"{q(rs['ratio_mae'])[0]:.2f} / {q(rs['ratio_mae'])[1]:.2f} / {q(rs['ratio_mae'])[2]:.2f}; fraction of splits with ratio <= 1/3: "
    f"{np.mean(np.array(rs['ratio_mae']) <= 1 / 3):.2f}."
)
w(
    f"* same, median-error ratio: p10/p50/p90 = {q(rs['ratio_median'])[0]:.2f} / {q(rs['ratio_median'])[1]:.2f} / {q(rs['ratio_median'])[2]:.2f}; "
    f"fraction <= 1/3: {np.mean(np.array(rs['ratio_median']) <= 1 / 3):.2f}."
)
w(
    "* ridge sweep on the fixed split (held-out MAE / MP2.5 MAE): "
    + ", ".join(f"{k}: {v['ratio_vs_mp25']:.2f}" for k, v in RB["ridge"].items())
    + "."
)
w(
    f"* stage 1 (descriptors -> series-derived Re(1/s)), held-out: R^2 = {RB['stage1']['r2']:.1f}, MAE = {RB['stage1']['mae']:.2f}."
)
w(
    f"* series-derived Re(1/s) vs the energy-optimal rho* (the one pole that makes MP3-level pole-removal exact): correlation {RB['rho_agreement']['corr']:.2f}, "
    f"median |difference| {RB['rho_agreement']['median_abs_diff']:.2f}, n={RB['rho_agreement']['n']}.\n"
)

# singularity classification
pts = R["points"]


def cls(p):
    if not np.isfinite(p["s_mod"]):
        return "none"
    a = p["s_arg"]
    door = "front-door" if np.cos(a) > 0 else "back-door"
    kind = "real" if (abs(a) < 0.3 or abs(abs(a) - np.pi) < 0.3) else "complex pair"
    return f"{door}, {kind}"


w(
    "### T5. Dominant-singularity classification (from the exact 20-term series; [M/M] Pade poles, M=5..9)\n"
)
from collections import Counter

c = Counter(
    (cls(p), "divergent (|s|<1)" if p["s_mod"] < 1 else "convergent") for p in pts
)
w("| class | convergent | divergent | total | median E3/E2 | median FCI/MP2 |")
w("|---|---:|---:|---:|---:|---:|")
for k in sorted({k[0] for k in c}):
    sel = [p for p in pts if cls(p) == k]
    w(
        f"| {k} | {c[(k, 'convergent')]} | {c[(k, 'divergent (|s|<1)')]} | {len(sel)} | {np.median([p['E'][3] / p['E'][2] for p in sel]):.2f} | {np.median([p['fci'] / p['E'][2] for p in sel]):.2f} |"
    )
w("")
w(
    "Dominant singularity vs bond stretch (|s|, arg in degrees; equilibrium -> most stretched):\n"
)
w("| system | stretch factors | |s| | arg (deg) |")
w("|---|---|---|---|")
byl = {}
for p in pts:
    byl.setdefault(p["name"].rsplit(" x", 1)[0], []).append(p)
for lab, ps in byl.items():
    if len(ps) < 2:
        continue
    fs = ", ".join("%g" % p["f"] for p in ps)
    mods = ", ".join("%.2f" % p["s_mod"] for p in ps)
    args = ", ".join("%.0f" % np.degrees(p["s_arg"]) for p in ps)
    w(f"| {lab} | {fs} | {mods} | {args} |")
w("")
# per-system table
w("### T6. Per-system errors vs FCI (pred - FCI, mEh) -- every point\n")
w(
    "`H` = held-out molecule. Learned columns use the model fit on the TRAIN molecules (for H rows these are true predictions; for train rows in-sample). Class = dominant singularity.\n"
)
cols = [
    ("MP2", "MP2"),
    ("MP2.5", "MP2.5"),
    ("MP3", "MP3"),
    ("Pade[0/1](E2,E3)", "[0/1]"),
    (L3, "learn MP3"),
    ("MP4", "MP4"),
    ("Pade[1/1](E2-E4)", "[1/1]"),
    ("QuadApprox(E0-E4)", "quad"),
    (L4, "learn MP4"),
]
w("| system | | FCI corr | " + " | ".join(c[1] for c in cols) + " | class (|s|) |")
w("|---|---|---:|" + "---:|" * len(cols) + "---|")
for p in pts:
    e = [(p["pred"][k] - p["fci"]) * 1e3 for k, _ in cols]
    w(
        f"| {p['name']} | {'H' if p['held'] else ''} | {p['fci'] * 1e3:.1f} | "
        + " | ".join(f"{x:.1f}" if abs(x) < 1000 else f"{x:.0f}" for x in e)
        + f" | {cls(p)} ({p['s_mod']:.2f}) |"
    )
w("")
w("### T7. Dropped points\n")
for lab, f, why in R["dropped"]:
    w(f"* {lab} x{f:g}: {why}")
w(
    "\nHeld-out molecules: "
    + ", ".join(R["held"])
    + ". Train molecules: "
    + ", ".join(sorted(set(R["mols"]) - set(R["held"])))
    + "."
)
open(os.path.join(HERE, "results/tables.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out[:80]))
