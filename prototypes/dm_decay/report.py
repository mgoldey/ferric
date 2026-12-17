"""Print the README tables from results/*.json:  report.py > results/tables.md"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TARGET = 0.05  # |dE| per heavy atom (uEh) that defines "same accuracy"
LABEL = {"ao": "AO D", "lowdin": "Lowdin", "chol-axis": "Cholesky (axis)",
         "chol-morton": "Cholesky (morton)", "chol-input": "Cholesky (input order)",
         "lmo": "LMO C (AO coef.)", "lmo_orth": "LMO S^1/2 C"}
MAIN = ["ao", "lowdin", "chol-axis", "chol-morton", "lmo", "lmo_orth"]


def load(stem):
    p = HERE / "results" / f"{stem}.json"
    return json.loads(p.read_text()) if p.exists() else None


def reps_of(r):
    return [k for k in LABEL if k in r["reps"]]


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def table_binned(r, step=2, maxd=44):
    names = reps_of(r)
    out = [f"| d (bohr) | " + " | ".join(LABEL[n] for n in names) + " |",
           "|---|" + "---|" * len(names)]
    for d in range(0, maxd, step):
        row = []
        for n in names:
            bm = r["reps"][n]["binned_max"]
            v = max(bm[d:d + step]) if d < len(bm) else 0.0
            row.append("-" if v == 0 else f"{v:.1e}")
        if all(c == "-" for c in row):
            break
        out.append(f"| {d}-{d + step} | " + " | ".join(row) + " |")
    return "\n".join(out)


def table_counts(stems, thr=("0.0001", "1e-06", "1e-08")):
    rs = [(s, load(s)) for s in stems]
    rs = [(s, r) for s, r in rs if r]
    names = [n for n in LABEL if any(n in r["reps"] for _, r in rs)]
    out = []
    for t in thr:
        out.append(f"\nElements above {float(t):.0e}: mean per row (max per row), reach in bohr\n")
        out.append("| system | nao | " + " | ".join(LABEL[n] for n in names) + " |")
        out.append("|---|---|" + "---|" * len(names))
        for s, r in rs:
            cells = []
            for n in names:
                if n not in r["reps"]:
                    cells.append("-")
                    continue
                c = r["reps"][n]["rows"][t]
                cells.append(f"{c['mean']:.0f} ({c['max']}), {r['reps'][n]['reach'][t]:.0f}")
            out.append(f"| {r['name']} | {r['nao']} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def growth(stems, t="1e-06"):
    rs = [(s, load(s)) for s in stems]
    rs = [(s, r) for s, r in rs if r]
    if len(rs) < 2:
        return ""
    names = [n for n in LABEL if all(n in r["reps"] for _, r in rs)]
    out = ["| rep | " + " | ".join(f"{r['name']}" for _, r in rs) + " | last/first | per-atom-count ratio |",
           "|---|" + "---|" * (len(rs) + 2)]
    for n in names:
        v = [r["reps"][n]["rows"][t]["mean"] for _, r in rs]
        nat = [r["nat"] for _, r in rs]
        out.append(f"| {LABEL[n]} | " + " | ".join(f"{x:.0f}" for x in v)
                   + f" | {v[-1] / v[0]:.2f} | {(v[-1] / v[0]) / (nat[-1] / nat[0]):.2f} |")
    return "\n".join(out)


def table_errors(stems, thr=("0.0001", "1e-06", "1e-08")):
    out = []
    for s in stems:
        r = load(s)
        if not r or "E_LR_ref" not in r:
            continue
        names = [n for n in LABEL if n in r["reps"] and "err" in r["reps"][n]]
        out.append(f"\n{r['name']} ({r['heavy']} heavy atoms, E_LR = {r['E_LR_ref']:.6f} Eh): "
                   "dE_LR in uEh (kept fraction of elements)\n")
        ts = list(r["reps"][names[0]]["err"].keys())
        out.append("| t | " + " | ".join(LABEL[n] for n in names) + " |")
        out.append("|---|" + "---|" * len(names))
        for t in ts:
            cells = []
            for n in names:
                e = r["reps"][n]["err"][t]
                cells.append(f"{e['dE_uEh']:+.3g} ({e['kept_frac']:.2f})")
            out.append(f"| {float(t):.0e} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def matched(r, target=TARGET):
    """Per rep: loosest sweep threshold with |dE|/heavy <= target for it and every tighter one."""
    res = {}
    for n in reps_of(r):
        er = r["reps"][n].get("err")
        if not er:
            continue
        ts = sorted((float(t) for t in er), reverse=True)  # loose -> tight
        ok = None
        for i, t in enumerate(ts):
            if all(abs(er[str(x)]["per_heavy_uEh"]) <= target for x in ts[i:]):
                ok = t
                break
        res[n] = ok
    return res


def table_matched(stems):
    out = []
    for s in stems:
        r = load(s)
        if not r or "E_LR_ref" not in r:
            continue
        m = matched(r)
        names = [n for n in m if m[n] is not None]
        wao = None
        if "ao" in m and m["ao"] is not None and "work" in r["reps"]["ao"]:
            wao = r["reps"]["ao"]["work"][str(m["ao"])]
        out.append(f"\n{r['name']}: loosest drop threshold with |dE| <= {TARGET} uEh per heavy atom "
                   f"({TARGET * r['heavy']:.2f} uEh total)\n")
        out.append("| rep | t | kept/row (mean) | reach (bohr) | extent@1e-6 mean (bohr) | "
                   "pairs/function | work vs AO |")
        out.append("|---|---|---|---|---|---|---|")
        for n in names:
            t = m[n]
            o = r["reps"][n]
            ts = str(t)
            rows = o["rows"][ts]["mean"]
            reach = o["reach"][ts]
            ext = o.get("extent", {}).get("1e-06", {}).get("mean")
            pp = o.get("pairs_per_function")
            w = o.get("work", {}).get(ts)
            rel = f"{w / wao:.2f}" if (w and wao) else "-"
            out.append(f"| {LABEL[n]} | {t:.0e} | {rows:.0f} | {reach:.0f} | {fmt(ext)} | "
                       f"{fmt(pp, 0)} | {rel} |")
    return "\n".join(out)


def table_extent(stems):
    out = ["| system | rep | extent@1e-4 mean/max | extent@1e-6 mean/max | extent@1e-8 mean/max |"
           " union bound@1e-6 mean | pairs/function |", "|---|---|---|---|---|---|---|"]
    for s in stems:
        r = load(s)
        if not r:
            continue
        for n in reps_of(r):
            e = r["reps"][n].get("extent")
            if not e:
                continue
            cell = lambda k: f"{e[k]['mean']:.1f} / {e[k]['max']:.1f}"  # noqa: E731
            b = r["reps"][n].get("extent_bound_1e-6", {}).get("mean")
            out.append(f"| {r['name']} | {LABEL[n]} | {cell('0.0001')} | {cell('1e-06')} | "
                       f"{cell('1e-08')} | {fmt(b)} | {fmt(r['reps'][n].get('pairs_per_function'), 0)} |")
    return "\n".join(out)


def main():
    alk = [s for s in ("alkane_16_def2-svp", "alkane_32_def2-svp", "alkane_64_def2-svp")]
    wat = ["water_16_def2-svp", "water_32_def2-svp", "water_64_def2-svp"]
    print("## counts\n" + table_counts(alk) + "\n" + table_counts(wat))
    print("\n## growth of the per-row count above 1e-6\n" + growth(alk) + "\n\n" + growth(wat))
    for s in alk + wat:
        r = load(s)
        if r:
            print(f"\n## binned max {s}\n" + table_binned(r))
    print("\n## errors" + table_errors(alk + wat))
    print("\n## matched" + table_matched(alk + wat))
    print("\n## extents\n" + table_extent(alk + wat))


if __name__ == "__main__":
    main()
