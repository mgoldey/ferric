#!/usr/bin/env python3
"""Amplitudes local CCD keeps against local LinLCCD at equal error.

Reads the JSON lines of scripts/local_ccd_proto.py. The error of a point is
its correlation energy minus that at eps=0 of the same method and molecule;
kept fractions are interpolated linearly in (log |error|, log kept). "abs"
matches the errors in mHartree, "rel" in percent of the method's own
correlation energy. "-" means the target lies outside the measured errors.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def curve(points, relative):
    exact = next(p["e_corr"] for p in points if p["eps"] == 0.0)
    rows = sorted((p for p in points if p["eps"] > 0.0), key=lambda p: -p["eps"])
    scale = 100.0 / abs(exact) if relative else 1e3
    err = np.array([abs(p["e_corr"] - exact) * scale for p in rows])
    kept = np.array([p["kept_fraction"] for p in rows])
    return err, kept


def kept_at(err, kept, target):
    """The first crossing of `target` on the way to tighter eps."""
    for k in range(len(err) - 1):
        hi, lo = err[k], err[k + 1]
        if hi >= target >= lo > 0.0 and hi > lo:
            w = np.log(hi / target) / np.log(hi / lo)
            return float(kept[k] * (kept[k + 1] / kept[k]) ** w)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    args = ap.parse_args()
    data = {}
    for line in Path(args.jsonl).read_text().splitlines():
        p = json.loads(line)
        data.setdefault((Path(p["xyz"]).stem, p["method"]), []).append(p)
    # one configuration per curve: the exact energy belongs to its settings
    settings = ("basis", "aux", "domain", "frozen_core", "localization")
    for (molecule, method), points in data.items():
        seen = {tuple(str(p.get(k)) for k in settings) for p in points}
        if len(seen) > 1:
            ap.error(f"{molecule} {method}: mixed settings {sorted(seen)}")
    molecules = list(dict.fromkeys(m for m, _ in data))
    for relative, targets, unit in (
        (False, (3.0, 1.0, 0.3), "mEh"),
        (True, (1.0, 0.3, 0.1), "% of E_corr"),
    ):
        print(
            f"\nkept fraction CCD / LinLCCD (ratio) at equal error in {unit}\n"
            + f"{'molecule':18s}"
            + "".join(f"{t:>26g}" for t in targets)
        )
        for m in molecules:
            cells = []
            for t in targets:
                a, b = (
                    kept_at(*curve(data[m, method], relative), t)
                    for method in ("ccd", "linlccd")
                )
                cells.append(
                    "-" if a is None or b is None else f"{a:.3f}/{b:.3f} ({a / b:.2f})"
                )
            print(f"{m:18s}" + "".join(f"{c:>26s}" for c in cells))


if __name__ == "__main__":
    main()
