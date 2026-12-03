"""Collect data/gate*.jsonl, take the lowest energy per (sys,basis,scale,local,variant,rank), print table."""

import json, glob, collections, sys

best = {}
for f in sorted(glob.glob("data/gate*.jsonl")):
    for l in open(f):
        d = json.loads(l)
        if d["local"] != "boys":
            continue
        k = (d["sys"], d["basis"], d["scale"], d["variant"], str(d["rank"]))
        if k not in best or d["E"] < best[k]["E"]:
            best[k] = d
T = collections.defaultdict(dict)
for k, d in best.items():
    T[(k[0], k[1], k[2], k[3])][k[4]] = d
order = ["1", "2", "3", "4", "5", "6", "full"]
print(
    "| system | basis | R/Re | ansatz | " + " | ".join(f"r={r}" for r in order) + " |"
)
print("|---|---|---|---|" + "---|" * len(order))
for key in sorted(T):
    row = T[key]
    cells = [f"{row[r]['pct']:.1f}" if r in row else "" for r in order]
    print(
        f"| {key[0]} | {key[1]} | {key[2]:g} | {key[3]} | " + " | ".join(cells) + " |"
    )
