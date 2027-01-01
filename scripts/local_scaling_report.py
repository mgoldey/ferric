#!/usr/bin/env python3
"""Tables from the sweep.jsonl of local_scaling.py: per method and scheme, wall
time, peak memory, kept fraction and error against the canonical energy by
system size; size exponents per pair of successive sizes; failed points.

    local_scaling_report.py sweep.jsonl > table.md
"""

import json
import math
import os
import re
import sys
from itertools import pairwise


def carbons(xyz):
    return int(re.sub(r"\D", "", os.path.basename(xyz)))


def main():
    with open(sys.argv[1]) as fh:
        rows = [json.loads(line) for line in fh]
    ref = {
        (r["method"], carbons(r["xyz"])): r["e_corr"]
        for r in rows
        if r["route"] == "canonical" and "failed" not in r
    }
    methods = list(dict.fromkeys(r["method"] for r in rows))
    failed = [r for r in rows if "failed" in r]
    loads = [r["load"] for r in rows if "load" in r]
    print(f"Load average over the points: {min(loads)} to {max(loads)}.")
    for method in methods:
        for route in ("canonical", "direct", "incore"):
            sel = [r for r in rows if r["method"] == method and r["route"] == route]
            if not sel:
                continue
            sizes = sorted({carbons(r["xyz"]) for r in sel})
            print(f"\n## {method}, {route}\n")
            head = [f"C{n}" for n in sizes]
            print("| scheme | eps | " + " | ".join(head) + " | time exponent |")
            print("|---|---|" + "---|" * (len(head) + 1))
            keys = dict.fromkeys((r["scheme"], r["eps"]) for r in sel)
            for scheme, eps in keys:
                pts = {
                    carbons(r["xyz"]): r
                    for r in sel
                    if (r["scheme"], r["eps"]) == (scheme, eps)
                }
                cells = []
                for n in sizes:
                    r = pts.get(n)
                    if r is None or "failed" in r:
                        cells.append("missing")
                        continue
                    text = f"{r['wall_s']:.1f} s, {r['peak_rss_gb']:.2f} GB"
                    if route != "canonical":
                        text += f", kept {r['keep_fraction']:.3f}"
                        if (method, n) in ref:
                            err = (r["e_corr"] - ref[method, n]) * 1e3
                            text += f", {err:+.3f} mEh"
                    cells.append(text)
                good = [n for n in sizes if n in pts and "failed" not in pts[n]]
                slopes = [
                    f"C{a}-C{b} N^{math.log(pts[b]['wall_s'] / pts[a]['wall_s']) / math.log(b / a):.1f}"
                    for a, b in pairwise(good)
                ]
                label = scheme if route != "canonical" else "-"
                e = f"{eps:g}" if route != "canonical" else "0"
                print(
                    f"| {label} | {e} | "
                    + " | ".join(cells + [", ".join(slopes)])
                    + " |"
                )
    if failed:
        print("\n## Failed points\n")
        for r in failed:
            print(f"- `{r['key']}`: {r['failed'][:200]}")


if __name__ == "__main__":
    main()
