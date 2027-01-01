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


def system(xyz):
    """(family, size) of `dir/alkane_8.xyz`; size `None` for a name without one.
    The family keeps the directory: same-named files elsewhere are other
    geometries."""
    stem = os.path.normpath(os.path.splitext(xyz)[0])
    m = re.fullmatch(r"(.*?[^_/\d])_?(\d+)", stem)
    return (m[1], int(m[2])) if m else (stem, None)


def molecule(row):
    """One geometry file: `polyene_4` and `polyene_04` share a size, not this."""
    return os.path.normpath(row["xyz"])


def group(row):
    """The calculations that share a table: one family in one pair of bases."""
    return (system(row["xyz"])[0], row.get("basis"), row.get("aux"))


def column(family, n):
    return family if n is None else f"{family} {n}"


def exponents(pts, sizes):
    good = [n for n in sizes if n and n in pts and "failed" not in pts[n]]
    return ", ".join(
        f"{a}-{b} N^{math.log(pts[b]['wall_s'] / pts[a]['wall_s']) / math.log(b / a):.1f}"
        for a, b in pairwise(good)
    )


def cell(r, ref):
    if r is None or "failed" in r:
        return "missing"
    text = f"{r['wall_s']:.1f} s, {r['peak_rss_gb']:.2f} GB"
    if r["route"] != "canonical":
        text += f", kept {r['keep_fraction']:.3f}"
        exact = ref.get((r["method"], group(r), molecule(r)))
        if exact is not None:
            text += f", {(r['e_corr'] - exact) * 1e3:+.3f} mEh"
    return text


def table(sel, route, ref):
    family = group(sel[0])[0]
    mols = sorted({molecule(r) for r in sel}, key=lambda m: (system(m)[1] or 0, m))
    sizes = [system(m)[1] for m in mols]
    # two geometries of one size: name the file, and fit no exponent through them
    head = [
        column(family, n) if sizes.count(n) == 1 else os.path.basename(m)
        for m, n in zip(mols, sizes)
    ]
    single = [n for n in sizes if sizes.count(n) == 1]
    print("| scheme | eps | " + " | ".join(head) + " | time exponent |")
    print("|---|---|" + "---|" * (len(head) + 1))
    for scheme, eps in dict.fromkeys((r["scheme"], r["eps"]) for r in sel):
        pts = {molecule(r): r for r in sel if (r["scheme"], r["eps"]) == (scheme, eps)}
        by_size = {system(m)[1]: r for m, r in pts.items()}
        cells = [cell(pts.get(m), ref) for m in mols]
        label = scheme if route != "canonical" else "-"
        e = f"{eps:g}" if route != "canonical" else "0"
        print(
            f"| {label} | {e} | "
            + " | ".join(cells + [exponents(by_size, single)])
            + " |"
        )


def main():
    with open(sys.argv[1]) as fh:
        rows = [json.loads(line) for line in fh]
    ref = {
        (r["method"], group(r), molecule(r)): r["e_corr"]
        for r in rows
        if r["route"] == "canonical" and "failed" not in r
    }
    failed = [r for r in rows if "failed" in r]
    loads = [r["load"] for r in rows if "load" in r]
    if loads:
        print(f"Load average over the points: {min(loads)} to {max(loads)}.")
    # a failed row of an older sweep records no bases and belongs to no table
    tables = dict.fromkeys(
        (r["method"], group(r)) for r in rows if r.get("basis") is not None
    )
    for method, key in tables:
        for route in ("canonical", "direct", "incore"):
            sel = [
                r
                for r in rows
                if (r["method"], group(r), r["route"]) == (method, key, route)
            ]
            if not sel:
                continue
            print(f"\n## {method}, {route}, {key[0]}, {key[1]}/{key[2]}\n")
            table(sel, route, ref)
    if failed:
        print("\n## Failed points\n")
        for r in failed:
            print(f"- `{r['key']}`: {r['failed'][:200]}")


if __name__ == "__main__":
    main()
