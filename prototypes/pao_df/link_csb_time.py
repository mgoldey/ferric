"""Time LinK exchange with Schwarz vs CSB screening (rows on/off), erfc vs coulomb.

Densities are the converged def2-SVP RHF densities in .big/ (sr_screen_sparse.py).
Needs AoIntegrals.link_k (ferric feat/link-csb-rows).
"""

import argparse
import time
from pathlib import Path

import numpy as np

import ferric

HERE = Path(__file__).resolve().parent
MOL = HERE.parents[1] / "testdata" / "molecules"
OMEGA = 0.42 * 0.529177  # 0.42 1/A in 1/bohr


def geometry(name: str) -> Path:
    if name.startswith("water_"):
        return HERE / ".big" / f"{name}.xyz"
    return MOL / f"{name}.xyz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--thresh", type=float, default=1e-10)
    a = ap.parse_args()
    for name in a.names:
        mol = ferric.Molecule.from_xyz(str(geometry(name)))
        ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled("def2-svp"))
        d = np.load(HERE / ".big" / f"{name}.npy")
        print(f"{name}: nao {d.shape[0]}", flush=True)
        ref = {}
        for op, om in (("coulomb", None), ("erfc", OMEGA)):
            for scr, rows in (("schwarz", False), ("csb", False), ("csb", True)):
                t = time.perf_counter()
                k, st = ints.link_k(d, op, om, a.thresh, screening=scr, csb_rows=rows)
                dt = time.perf_counter() - t
                dk = float(np.abs(k - ref[op]).max()) if op in ref else 0.0
                ref.setdefault(op, k)
                print(
                    f"  {op:7s} {scr:7s} rows={'on ' if rows else 'off'} {dt:8.1f} s"
                    f"  quartets {st['quartets']:>12,d}  rows skipped"
                    f" {st['csb_rows_skipped']:>10,d}  max|dK| {dk:.1e}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
