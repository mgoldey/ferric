"""Per-phase memory growth from memprobe traces, fitted and extrapolated to C40.

usage: fit.py [VARIANT] [BUDGET]   (defaults: wb97x_link 4)

For each chain length it reads traces/c{N}_{VARIANT}_{BUDGET}.json and takes,
per pool label, the largest reservation seen (the label's planned in-core size
at that budget), plus the peak RSS and the RSS-minus-pool gap at the RSS peak.
Each series is fitted to a*nbf^p over the measured points (log-log least
squares on the largest three) and extrapolated to C40 (nbf 970). The DF
tensors also get their closed form (naux*nbf^2*8 unpacked, naux*nbf(nbf+1)/2*8
packed) so the fit can be checked against arithmetic.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
NBF = {8: 202, 12: 298, 16: 394, 20: 490, 24: 586, 40: 970}
NAUX = {8: 924, 12: 1368, 16: 1812, 20: 2256, 24: 2700, 40: 4476}
LINE = re.compile(r"^\s*([0-9.]+) GB\s+(.*)$")


def per_label(trace: dict) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for _t, _rss, occ in trace.get("occupancy", []):
        for line in occ.splitlines()[1:]:
            m = LINE.match(line)
            if m:
                lab = re.sub(r"\(n=\d+\)", "(n=..)", m.group(2).strip())
                out[lab] = max(out[lab], float(m.group(1)))
    return out


def fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if y > 0][-3:]
    if len(pts) < 2:
        return float("nan"), float("nan")
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    p = sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts)
    return math.exp(my - p * mx), p


def main() -> None:
    variant = sys.argv[1] if len(sys.argv) > 1 else "wb97x_link"
    budget = sys.argv[2] if len(sys.argv) > 2 else "4"
    rows: dict[int, dict] = {}
    for n in sorted(NBF):
        f = HERE / f"traces/c{n}_{variant}_{budget}.json"
        if f.exists():
            d = json.loads(f.read_text())
            if d.get("aborted") or d.get("error"):
                continue
            rows[n] = d
    if not rows:
        sys.exit(f"no traces for {variant} {budget}")
    labels: dict[str, dict[int, float]] = defaultdict(dict)
    for n, d in rows.items():
        for lab, gb in per_label(d).items():
            labels[lab][n] = gb
        labels["PEAK RSS"][n] = d["peak_rss_gb"]
        labels["pool peak"][n] = d["pool_peak_gb"]
    ns = sorted(rows)
    print(f"{variant}, memory_budget_gb={budget}: GB per pool label (largest reservation), "
          f"fit a*nbf^p, C40 = nbf 970")
    print(f"{'label':58s}" + "".join(f"{'C' + str(n):>8s}" for n in ns) + f"{'p':>6s}{'C40':>8s}")
    for lab, vals in sorted(labels.items(), key=lambda kv: -max(kv[1].values())):
        xs = [NBF[n] for n in ns if n in vals]
        ys = [vals[n] for n in ns if n in vals]
        a, p = fit(xs, ys)
        c40 = a * 970**p if not math.isnan(a) else float("nan")
        cells = "".join(f"{vals[n]:8.3f}" if n in vals else f"{'-':>8s}" for n in ns)
        print(f"{lab[:58]:58s}{cells}{p:6.2f}{c40:8.2f}")
    print("closed forms (GB):")
    for n in ns + [40]:
        nb, na = NBF[n], NAUX[n]
        print(f"  C{n:<3d} nbf {nb:4d} naux {na:5d}: unpacked naux*nbf^2*8 {na * nb * nb * 8 / 1e9:7.2f}"
              f"  packed {na * nb * (nb + 1) / 2 * 8 / 1e9:7.2f}  packed f32 {na * nb * (nb + 1) / 2 * 4 / 1e9:7.2f}")


if __name__ == "__main__":
    main()
