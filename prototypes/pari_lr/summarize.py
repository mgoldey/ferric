"""Markdown tables from acc.jsonl (accuracy) and scaling.jsonl / counts.jsonl (cost)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def load(name):
    p = HERE / name
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def accuracy():
    recs = {}
    for r in load("acc.jsonl"):
        if r["omega"] == 0.3 and r.get("extra_h") is None:
            recs[(r["mol"], r["extra"])] = r  # last run wins
    order = ["water", "hcl", "hbr", "ch3br", "water6", "alkane_8", "alkane_16", "sulfamethoxazole"]
    for extra in (0, 1):
        print(f"\n### omega basis{' + 1 shell per l' if extra else ''} (robust dE / plain dE, uEh; "
              "per heavy atom in brackets; aux per pair mean)\n")
        print("| molecule | heavy | naux | global | pari | pari r3 | pari r4 | pari r5 | "
              "pari min eig(K,S) | bound/actual (pari) |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for m in order:
            r = recs.get((m, extra))
            if r is None:
                continue
            rows = {x["scheme"]: x for x in r["rows"]}
            h = r["heavy"]

            def cell(s):
                x = rows.get(s)
                if x is None:
                    return "–"
                return (f"{x['robust']['dE']:.3f} ({x['robust']['dE'] / h:.3f}) / "
                        f"{x['plain']['dE']:.2f} @{x['aux_mean']:.0f}")
            p = rows["pari"]
            print(f"| {m} | {h} | {r['naux']} | {cell('global')} | {cell('pari')} | {cell('pari_r3')} | "
                  f"{cell('pari_r4')} | {cell('pari_r5')} | {p['robust']['min_eig']:.1e} | "
                  f"{p['bound'] / max(p['robust']['dE'], 1e-9):.0f} |")


def scaling():
    print("\n### cost (t_K, projected density)\n")
    print("| n | t_K | nao | naux | LinK quartets | LinK s | build GF (H+Y) | build s | setup eri3 "
          "| Z words | coef words | dE uEh |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    link = {}
    for r in load("scaling.jsonl"):
        if "link_quartets" in r:
            link[r["mol"]] = (r["link_quartets"], r["t_link"])
    for r in load("scaling.jsonl"):
        c = r["counts"] if "counts" in r else r["ops"]
        q, tl = link.get(r["mol"], (float("nan"), float("nan")))
        gf = (c["h_flops"] + c["y_flops"]) / 1e9
        print(f"| {r['mol']} | {r['t_K']:g} | {r['nao']} | {r['naux']} | {q:.3g} | {tl:.0f} | {gf:.0f} | "
              f"{r.get('t_build', float('nan')):.0f} | {c['eri3_robust'] + c['eri3_fit']:.3g} | "
              f"{c['z_words']:.3g} | {c['coef_words']:.3g} | "
              f"{r['dE'] if r.get('dE') is not None else float('nan'):.3f} |")


if __name__ == "__main__":
    what = sys.argv[1:] or ["acc", "scaling"]
    if "acc" in what:
        accuracy()
    if "scaling" in what:
        scaling()
