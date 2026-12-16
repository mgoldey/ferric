"""Tables and scaling exponents from timing.sh's time_C*.json / time_proj_C*.json.

Exponents are least-squares slopes of log(time) vs log(nao), over all sizes
and over the last two (the local slope steepens until its domains saturate).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
GFLOPS = 10.0  # assumed rate for the global DF-K flop model


def load(prefix):
    out = {}
    for f in sorted(HERE.glob(f"{prefix}_C*.json")):
        d = json.loads(f.read_text())
        out[d["n"]] = d
    return dict(sorted(out.items()))


def run(d, fit, tm):
    for r in d["runs"]:
        if r.get("fit", "pair") == fit and r["tm"] == tm and r.get("mode", "atom") == "atom":
            return r
    return None


def slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    return np.polyfit(x, y, 1)[0]


def main():
    sc = load("time")
    proj = {d["n"]: d for d in (json.loads(f.read_text())
                                for f in sorted(HERE.glob("time_proj_C*.json")))}
    ns = list(sc)
    print("| C | nao | nocc | naux | exact link_k (s) | global setup + k (s) | "
          "local pair tm1e-4 (s) | local lmo-fit tm1e-4 (s) |")
    print("|---|---|---|---|---|---|---|---|")
    rows = {"exact": [], "global": [], "pair": [], "lmo": []}
    for n in ns:
        d = sc[n]
        rp, rl = run(d, "pair", 1e-4), run(d, "lmo", 1e-4)
        g = d.get("t_global_setup", np.nan) + d.get("t_global_k", np.nan)
        rows["exact"].append(d.get("t_exact", np.nan))
        rows["global"].append(g)
        rows["pair"].append(rp["time"]["total"] if rp else np.nan)
        rows["lmo"].append(rl["time"]["total"] if rl else np.nan)
        print(f"| {n} | {d['nao']} | {d['nocc']} | {d['naux']} | {rows['exact'][-1]:.1f} | "
              f"{g:.1f} | {rows['pair'][-1]:.1f} | {rows['lmo'][-1]:.1f} |")
    nao = [sc[n]["nao"] for n in ns]
    print("\nexponents vs nao (all sizes with data / last two):")
    for k, v in rows.items():
        v = np.asarray(v)
        ok = np.isfinite(v)
        x = np.asarray(nao)[ok]
        if ok.sum() >= 2:
            print(f"  {k:7s} all {slope(x, v[ok]):.2f}   last two {slope(x[-2:], v[ok][-2:]):.2f}"
                  f"   ({', '.join(f'C{n}' for n, o in zip(ns, ok) if o)})")

    print("\naccuracy and domains (dE vs exact link_k, uEh; min eig of K c = l S c):")
    print("| C | fit | tm | dE | min eig | exact min eig | |M| atoms | |D| atoms | D aux mean/max |"
          " time split eri3/contract/fit/kloc/other (s) | GFLOP | dense GFLOP/s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        d = sc[n]
        for r in sorted(d["runs"], key=lambda r: (r.get("fit", "pair"), -r["tm"])):
            t = r["time"]
            gf = (r["flops"]["contract"] + r["flops"]["fit"] + r["flops"]["kloc"]) / 1e9
            rate = gf / (t["contract"] + t["fit"] + t["kloc"])
            print(f"| {n} | {r.get('fit', 'pair')} | {r['tm']:g} | {r.get('dE', np.nan):.3f} | "
                  f"{r.get('mineig', np.nan):.2e} | {d.get('mineig_exact', np.nan):.2e} | "
                  f"{r['M_atoms']:.1f} | {r['D_atoms']:.1f} | {r['D_aux']:.0f}/{r['D_aux_max']:.0f} | "
                  f"{t['eri3_block']:.1f}/{t['contract']:.1f}/{t['fit']:.1f}/{t['kloc']:.1f}/"
                  f"{t['other']:.2f} | {gf:.0f} | {rate:.0f} |")

    if proj:
        print("\nprojected (STO-3G -> def2-SVP) timing density:")
        print("| C | nao | exact link_k (s) | local pair (s) | local lmo-fit (s) | |M| | |D| | GFLOP pair |")
        print("|---|---|---|---|---|---|---|---|")
        pn = sorted(proj)
        for n in pn:
            d = proj[n]
            rp, rl = run(d, "pair", 1e-4), run(d, "lmo", 1e-4)
            gf = sum(rp["flops"][k] for k in ("contract", "fit", "kloc")) / 1e9
            print(f"| {n} | {d['nao']} | {d.get('t_exact', np.nan):.1f} | {rp['time']['total']:.1f} | "
                  f"{rl['time']['total']:.1f} | {rp['M_atoms']:.1f} | {rp['D_atoms']:.1f} | {gf:.0f} |")
        if len(pn) >= 2:
            x = [proj[n]["nao"] for n in pn]
            for k, f in (("exact", lambda d: d.get("t_exact", np.nan)),
                         ("pair", lambda d: run(d, "pair", 1e-4)["time"]["total"]),
                         ("lmo", lambda d: run(d, "lmo", 1e-4)["time"]["total"]),
                         ("pair GFLOP", lambda d: sum(run(d, "pair", 1e-4)["flops"][k]
                                                      for k in ("contract", "fit", "kloc"))),
                         ("Gtriples", lambda d: run(d, "pair", 1e-4)["flops"]["triples_ao"])):
                print(f"  exponent C{pn[0]}->C{pn[-1]} {k}: {slope(x, [f(proj[n]) for n in pn]):.2f}")

    print("\nglobal DF-K flop model 4 naux nao^2 nocc (in-core, no spill) at "
          f"{GFLOPS:g} GFLOP/s:")
    for n in ns:
        d = sc[n]
        f = 4.0 * d["naux"] * d["nao"] ** 2 * d["nocc"]
        print(f"  C{n}: {f / 1e9:.0f} GFLOP -> {f / 1e9 / GFLOPS:.1f} s"
              f"   (measured k(D) {d.get('t_global_k', float('nan')):.1f} s)")


if __name__ == "__main__":
    main()
