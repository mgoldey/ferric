"""Write data/tables.md: gate table (rank<=4) vs CISD/CCSD(T)."""

import json, glob, collections

best = {}
for f in sorted(glob.glob("data/gate*.jsonl")):
    for l in open(f):
        d = json.loads(l)
        if d["local"] != "boys":
            continue
        k = (d["sys"], d["basis"], d["scale"], d["variant"], str(d["rank"]))
        if k not in best or d["E"] < best[k]["E"]:
            best[k] = d
refs = {}
for l in open("data/refs.jsonl"):
    d = json.loads(l)
    refs[(d["sys"], d["basis"], d["scale"])] = d


def g(sys_, basis, sc, var, r):
    d = best.get((sys_, basis, sc, var, str(r)))
    return None if d is None else d["pct"]


def mono(sys_, basis, sc, var, r):
    """superset ansatz cannot be worse: orb >= hf, rot >= orb (min over supersets, flagged)"""
    chain = {
        "hf": ["hf"],
        "orb": ["hf", "orb"],
        "rot": ["hf", "orb", "rot"],
        "spin": ["spin"],
    }[var]
    if g(sys_, basis, sc, var, r) is None:
        return None  # only report variants that were actually run
    v = [g(sys_, basis, sc, c, r) for c in chain]
    v = [x for x in v if x is not None]
    return max(v)


f = lambda x: "-" if x is None else f"{x:.1f}"
out = []
out.append(
    "| system | basis | R/Re | J-S rank4 (orb) | J-S rank4 +K (rot) | J-S full-rank (orb) | J-S full-rank +K | CISD | CCSD | CCSD(T) |"
)
out.append("|---|---|---|---|---|---|---|---|---|---|")
for (s, b, sc), r in sorted(refs.items()):
    out.append(
        f"| {s} | {b} | {sc:g} | {f(mono(s, b, sc, 'orb', 4))} | {f(mono(s, b, sc, 'rot', 4))} | {f(mono(s, b, sc, 'orb', 'full'))} | {f(mono(s, b, sc, 'rot', 'full'))} | "
        f"{f(r.get('pct_cisd'))} | {f(r.get('pct_ccsd'))} | {f(r.get('pct_ccsd_t'))} |"
    )
open("data/tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
