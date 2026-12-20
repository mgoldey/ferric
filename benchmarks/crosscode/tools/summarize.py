import itertools
import json
import math
import sys

with open(sys.argv[1]) as fh:
    rows = json.load(fh)
CODES = ["ferric", "pyscf", "psi4", "nwchem"]
CASES = [
    ("pbe0-exact", "PBE0/def2-SVP, exact four-centre J/K"),
    ("pbe0-df", "PBE0/def2-SVP, J/K density-fitted (def2-universal-JKFIT)"),
    ("rimp2", "RI-MP2/def2-SVP on DF-HF (all electrons)"),
]
NBF = {1: 24}
get = {(r["case"], r["code"], r["n"]): r for r in rows}
ns = sorted({r["n"] for r in rows})
out = []
for case, title in CASES:
    codes = [c for c in CODES if any((case, c, n) in get for n in ns)]
    if not codes:
        continue
    out.append(f"### {title}\n")
    out.append(
        "Wall time per run, seconds (whole process, 4 threads; median of 3 under 20 s):\n"
    )
    out.append("| n | atoms | nbf | " + " | ".join(codes) + " |")
    out.append("|---:|---:|---:|" + "---:|" * len(codes))
    for n in ns:
        cells = []
        for c in codes:
            r = get.get((case, c, n))
            cells.append(
                "—" if not r else (f"{r['seconds']:.2f}" if r["ok"] else "failed")
            )
        out.append(f"| {n} | {3 * n} | {24 * n} | " + " | ".join(cells) + " |")
    out.append("")
    # speed relative to ferric
    if "ferric" in codes:
        out.append("Time relative to ferric (x slower):\n")
        others = [c for c in codes if c != "ferric"]
        out.append("| n | " + " | ".join(others) + " |")
        out.append("|---:|" + "---:|" * len(others))
        for n in ns:
            f = get.get((case, "ferric", n))
            cells = []
            for c in others:
                r = get.get((case, c, n))
                cells.append(
                    f"{r['seconds'] / f['seconds']:.1f}"
                    if (r and f and r["ok"] and f["ok"])
                    else "—"
                )
            out.append(f"| {n} | " + " | ".join(cells) + " |")
        out.append("")
    # scaling exponent
    out.append("Local scaling exponent d ln t / d ln n:\n")
    out.append("| n | " + " | ".join(codes) + " |")
    out.append("|---:|" + "---:|" * len(codes))
    for a, b in itertools.pairwise(ns):
        cells = []
        for c in codes:
            ra, rb = get.get((case, c, a)), get.get((case, c, b))
            cells.append(
                f"{math.log(rb['seconds'] / ra['seconds']) / math.log(b / a):.2f}"
                if (ra and rb and ra["ok"] and rb["ok"])
                else "—"
            )
        out.append(f"| {a}->{b} | " + " | ".join(cells) + " |")
    out.append("")
    # energies vs ferric
    if "ferric" in codes:
        others = [c for c in codes if c != "ferric"]
        out.append("Energy minus ferric's, µHa:\n")
        out.append("| n | ferric (Ha) | " + " | ".join(others) + " |")
        out.append("|---:|---:|" + "---:|" * len(others))
        for n in ns:
            f = get.get((case, "ferric", n))
            if not f or not f["ok"]:
                continue
            cells = []
            for c in others:
                r = get.get((case, c, n))
                cells.append(
                    f"{(r['energy'] - f['energy']) * 1e6:+.1f}"
                    if (r and r["ok"])
                    else "—"
                )
            out.append(f"| {n} | {f['energy']:.8f} | " + " | ".join(cells) + " |")
        out.append("")
print("\n".join(out))
