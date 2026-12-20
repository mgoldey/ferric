"""Why ferric's PBE0 reads ~1 uHa per water below PySCF's and Psi4's defaults.

ferric's Becke partition uses Becke's (1988) atomic-size adjustment,
chi = R_A / R_B (PySCF's ``becke_atomic_radii_adjust``). PySCF's default,
``treutler_atomic_radii_adjust``, and Psi4's use chi = sqrt(R_A / R_B). On one
radial x angular grid the two partitions differ by their quadrature errors,
which add up along a hydrogen-bonded chain. This script runs PySCF with both
adjustments on (H2O)_n, PBE0/def2-SVP, exact J/K, on a flat grid, and with
--ladder also on finer grids so both can be compared with the converged value.

    python benchmarks/xc-grid/partition_adjust_pyscf.py --n 1,2,4
    python benchmarks/xc-grid/partition_adjust_pyscf.py --n 4 --ladder

Needs PySCF. ferric's own energy for the same chain on the same grid is
``ferric.run_dft(..., grid_radial=75, grid_angular=302, grid_prune="none",
df_j_aux="", df_k_aux="")``; it matches the Becke-adjusted PySCF column.
"""

# SPDX-License-Identifier: MIT OR Apache-2.0

from __future__ import annotations

import argparse

from pyscf import dft, gto
from pyscf.dft import radi

CHAIN_SPACING = 2.85  # Angstrom
WATER = [("O", 0.0, 0.0, 0.0), ("H", 0.9572, 0.0, 0.0), ("H", -0.239987, 0.926627, 0.0)]
ADJUST = {
    "becke": radi.becke_atomic_radii_adjust,
    "treutler": radi.treutler_atomic_radii_adjust,
}


def energy(n: int, grid: tuple[int, int], adjust: str) -> float:
    atoms = [
        (s, (x + i * CHAIN_SPACING, y, z)) for i in range(n) for s, x, y, z in WATER
    ]
    mol = gto.M(atom=atoms, basis="def2-svp", unit="Angstrom", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "pbe0"
    mf.grids.atom_grid = grid
    mf.grids.prune = None
    mf.grids.radii_adjust = ADJUST[adjust]
    mf.conv_tol = 1e-10
    return mf.kernel()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", default="1,2,4", help="chain lengths, comma-separated")
    ap.add_argument("--ladder", action="store_true", help="add 99x590 .. 200x1202")
    args = ap.parse_args()
    grids = [(75, 302)] + ([(99, 590), (150, 974), (200, 1202)] if args.ladder else [])
    for n in map(int, args.n.split(",")):
        for grid in grids:
            eb, et = energy(n, grid, "becke"), energy(n, grid, "treutler")
            print(
                f"(H2O){n} {grid[0]}x{grid[1]}: becke {eb:.10f}  treutler {et:.10f}"
                f"  becke - treutler {(eb - et) * 1e6:+.2f} uHa",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
