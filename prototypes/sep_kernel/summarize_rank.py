import json, sys
from collections import defaultdict
rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "results_rank.jsonl")]
ts = sorted({r["t"] for r in rows}, reverse=True)
for tol in ("1e-06", "1e-08", "1e-10"):
    print(f"\n## rank at tol {tol} (h/2 agrees: {all(r['rank_'+tol]==r['rank_'+tol+'_h/2'] for r in rows)})")
    print("| system | dir | extent bohr | 1D pairs | " + " | ".join(f"t={t}" for t in ts) + " |")
    print("|---|---|---|---|" + "---|" * len(ts))
    key = defaultdict(dict)
    for r in rows:
        key[(r["system"], r["dir"])][r["t"]] = r
    for (s, d), m in key.items():
        any_r = next(iter(m.values()))
        print(f"| {s} | {d} | {any_r['extent_bohr']} | {any_r['n_pairs_1d']} | " +
              " | ".join(str(m[t]["rank_" + tol]) if t in m else "" for t in ts) + " |")
