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


def tag(r):
    return r["name"] if r["basis"] == "def2-svp" else f"{r['name']} ({r['basis']})"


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
            out.append(f"| {tag(r)} | {r['nao']} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def table_reach(stems):
    rs = [load(s) for s in stems]
    rs = [r for r in rs if r]
    names = [n for n in LABEL if all(n in r["reps"] for r in rs)]
    out = ["| rep | " + " | ".join(f"{tag(r)} {t}" for t in ("1e-04", "1e-06", "1e-08")
                                  for r in rs) + " |", "|---|" + "---|" * (3 * len(rs))]
    key = {"1e-04": "0.0001", "1e-06": "1e-06", "1e-08": "1e-08"}
    for n in names:
        out.append(f"| {LABEL[n]} | " + " | ".join(
            f"{r['reps'][n]['reach'][key[t]]:.0f}" for t in key for r in rs) + " |")
    out.append("| (molecule length) | " + " | ".join(f"{r['size_bohr']:.0f}" for t in key for r in rs) + " |")
    return "\n".join(out)


def growth(stems, t="1e-06"):
    rs = [(s, load(s)) for s in stems]
    rs = [(s, r) for s, r in rs if r]
    if len(rs) < 2:
        return ""
    names = [n for n in LABEL if all(n in r["reps"] for _, r in rs)]
    out = ["| rep | " + " | ".join(f"{tag(r)}" for _, r in rs) + " | last/first | per-atom-count ratio |",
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
        out.append(f"\n{tag(r)} ({r['heavy']} heavy atoms, E_LR = {r['E_LR_ref']:.6f} Eh): "
                   "dE_LR in uEh (kept fraction of elements)\n")
        ts = list(r["reps"][names[0]]["err"].keys())
        out.append("| t | " + " | ".join(LABEL[n] for n in names) + " |")
        out.append("|---|" + "---|" * len(names))
        for t in ts:
            cells = []
            for n in names:
                e = r["reps"][n]["err"][t]
                star = "*" if e.get("second_order_uEh") is None and abs(e["dE_uEh"]) > 0.01 else ""
                cells.append(f"{e['dE_uEh']:+.3g}{star} ({e['kept_frac']:.2f})")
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
        out.append(f"\n{tag(r)}: loosest drop threshold with |dE| <= {TARGET} uEh per heavy atom "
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
            out.append(f"| {tag(r)} | {LABEL[n]} | {cell('0.0001')} | {cell('1e-06')} | "
                       f"{cell('1e-08')} | {fmt(b)} | {fmt(r['reps'][n].get('pairs_per_function'), 0)} |")
    return "\n".join(out)


def table_backtransform():
    out = []
    for stem in ("alkane_32", "alkane_64", "water_32"):
        p = HERE / "results" / f"backtransform_{stem}_def2-svp.json"
        if not p.exists():
            continue
        b = json.loads(p.read_text())
        out.append(f"\n{stem}: max |T| per 4-bohr atom-atom distance window\n")
        names = list(b["bins"])
        out.append("| d (bohr) | " + " | ".join(names) + " |")
        out.append("|---|" + "---|" * len(names))
        n = len(b["bins"][names[0]])
        for d in range(0, n, 4):
            cells = [max(b["bins"][k][d:d + 4]) for k in names]
            if cells[0] == 0 and cells[1] == 0:
                break
            out.append(f"| {d}-{d + 4} | " + " | ".join(f"{c:.1e}" for c in cells) + " |")
        out.append(f"\n{stem}: AO elements of the back-transformed truncated D'"
                   " (per row above 1e-6 / 1e-8, reach bohr)\n")
        out.append("| D | per row 1e-6 | reach 1e-6 | per row 1e-8 | reach 1e-8 |")
        out.append("|---|---|---|---|---|")
        for k, v in b["back"].items():
            out.append(f"| {k} | {v['1e-06']['per_row']:.0f} | {v['1e-06']['reach']:.0f} | "
                       f"{v['1e-08']['per_row']:.0f} | {v['1e-08']['reach']:.0f} |")
    return "\n".join(out)


def main():
    alk = [s for s in ("alkane_16_def2-svp", "alkane_32_def2-svp", "alkane_64_def2-svp")]
    wat = ["water_16_def2-svp", "water_32_def2-svp", "water_64_def2-svp"]
    print("## counts\n" + table_counts(alk) + "\n" + table_counts(wat))
    print("\n## growth of the per-row count above 1e-6\n" + growth(alk) + "\n\n" + growth(wat))
    print("\n## reach\n" + table_reach(alk) + "\n\n" + table_reach(wat))
    for s in alk + wat:
        r = load(s)
        if r:
            print(f"\n## binned max {s}\n" + table_binned(r))
    cc = ["alkane_16_cc-pvdz"]
    print("\n## cc-pVDZ counts\n" + table_counts(cc))
    print("\n## errors" + table_errors(alk + wat + cc))
    print("\n## matched" + table_matched(alk + wat + cc))
    print("\n## extents\n" + table_extent(alk + wat + cc))
    print("\n## backtransform\n" + table_backtransform())


if __name__ == "__main__":
    main()
