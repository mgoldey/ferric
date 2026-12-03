"""Markdown tables from results/*.json (what README.md quotes)."""

import glob
import json
import os

R = os.path.join(os.path.dirname(__file__), "results")


def fmt(x, p=3):
    return "-" if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))


def table_a():
    print("### (a) predicted vs actual\n")
    print(
        "| mol | method | selection | n | R2 first | R2 +2nd | under>3x | over>3x | max under | median act/pred |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for f in sorted(glob.glob(f"{R}/exp_a_*.json")):
        j = json.load(open(f))
        for sel in (
            "rel<1e-2 & actual>=1e-8",
            "pred1 in [1e-8,1e-4)",
            "actual in [1e-8,1e-4)",
            "all actual>=1e-8",
        ):
            v = j["summary"].get(sel)
            if not v:
                continue
            a, b = v["first"], v.get("second", {})
            print(
                f"| {j['mol']} | {j['method']} | {sel} | {a['n']} | {a['R2']:.3f} | {fmt(b.get('R2'))} | {a['under3x']:.3f} | {a['over3x']:.3f} | {a['max_under']:.1f} | {a['median_ratio']:.3f} |"
            )


def table_b():
    print(
        "### (b) auxiliary functions kept at fixed |dE| (smallest k with |dE|<=tol for every larger k scanned)\n"
    )
    for tol in ("1e-06", "1e-05", "0.0001"):
        print(f"\n|dE| <= {float(tol) * 1e6:g} uEh\n")
        print(
            "| mol | method | naux | frob | naf | naf_d | adj (1st order) | adj2 (1st+2nd, per direction) | adjmid | oracle | adj / best baseline |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for f in sorted(glob.glob(f"{R}/exp_b_*.json")):
            j = json.load(open(f))
            r = j["res"]
            g = lambda n: (r.get(n) or {}).get(f"k_{float(tol):g}")
            base = [g(n) for n in ("frob", "naf", "naf_d") if g(n)]
            ratio = (g("adj") / min(base)) if g("adj") and base else None
            print(
                f"| {j['mol']} | {j['method']} | {j['naux']} | {fmt(g('frob'))} | {fmt(g('naf'))} | {fmt(g('naf_d'))} | {fmt(g('adj'))} | {fmt(g('adj2'))} | {fmt(g('adjmid'))} | {fmt(g('oracle'))} | {fmt(ratio, 2)} |"
            )


def table_c():
    print("### (c) knapsack vs best uniform\n")
    for f in sorted(glob.glob(f"{R}/knapsack_*.json")):
        j = json.load(open(f))
        print(f"\n{j['mol']} (exact program {j['full_flops']:.3e} modelled FLOPs)\n")
        print(
            "| tol uEh | policy | rel. cost | realised dE uEh | certificate uEh | plan |"
        )
        print("|---|---|---|---|---|---|")
        for tol, row in j["plans"].items():
            for k, v in row.items():
                cert = v.get("certificate")
                plan = (
                    f"k(oo,ov,vv)={v.get('ks')} f32={v.get('f32')} t1={v.get('t1')}"
                    if "ks" in v
                    else f"{v.get('basis')} k={v.get('k')} t1={v.get('t1')} f32={v.get('f32')}"
                )
                print(
                    f"| {float(tol) * 1e6:g} | {k} | {v['rel_cost']:.3f} | {v['realised'] * 1e6:.2f} | {fmt(cert * 1e6 if cert else None, 2)} | {plan} |"
                )


if __name__ == "__main__":
    table_a()
    print()
    table_b()
    print()
    table_c()
