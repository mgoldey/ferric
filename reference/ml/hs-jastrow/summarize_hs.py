import json, collections

rows = [json.loads(l) for l in open("data/hs_sto3g.jsonl")]
G = collections.OrderedDict()
for d in rows:
    G.setdefault((d["sys"], d["scale"], d["rank"]), []).append(d)
print(
    "| system | R/Re | rank | brute % | max sqrt|lam|*range(v.n) | q for |dE|<1e-4 | <1e-6 | <1e-8 | K at 1e-8 | max |NOCI - FCI-space| |"
)
print("|---|---|---|---|---|---|---|---|---|---|")
for (s, sc, r), L in G.items():
    L.sort(key=lambda d: d["q"])

    def need(tol):
        for i, d in enumerate(L):
            if all(abs(e["dE_vs_brute"]) < tol for e in L[i:]):
                return d["q"]
        return None

    n8 = need(1e-8)
    dn = max(
        (abs(d["noci_minus_fcispace"]) for d in L if "noci_minus_fcispace" in d),
        default=float("nan"),
    )
    f = lambda v: ">12" if v is None else str(v)
    print(
        f"| {s} | {sc:g} | {r} | {L[0]['pct']:.1f} | {max(L[0]['a_max']):.2f} | {f(need(1e-4))} | {f(need(1e-6))} | {f(n8)} | {f(n8) if n8 is None else n8**r} | {dn:.1e} |"
    )
