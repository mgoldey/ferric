"""Time the direct J/K build with Schwarz vs CSB screening, Coulomb vs erfc.

ints.jk(D, op, omega, thresh, screening=...) runs the same direct J/K the SCF
uses (`[scf] screening`), so the ratio of wall times is what an SCF would see
per build. K differences are reported against the Schwarz-screened build.
"""

import argparse
import time

import numpy as np
import ferric

ANG = 1.0 / 0.529177210903


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz")
    ap.add_argument("density")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--thresh", type=float, default=1e-10)
    args = ap.parse_args()
    w = args.omega / ANG
    mol = ferric.Molecule.from_xyz(args.xyz)
    ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled(args.basis))
    d = np.load(args.density)
    d = 0.5 * (d + d.T)
    ref = {}
    print(f"{args.xyz.split('/')[-1]}: atoms={mol.natoms()} nao={d.shape[0]}", flush=True)
    for op, om in (("coulomb", None), ("erfc", w)):
        for scr in ("schwarz", "csb"):
            t0 = time.perf_counter()
            j, k = ints.jk(d, op, om, args.thresh, screening=scr)
            dt = time.perf_counter() - t0
            if scr == "schwarz":
                ref[op] = (dt, k)
                extra = ""
            else:
                t_s, k_s = ref[op]
                extra = f"  speedup vs schwarz {t_s/dt:.2f}x  max|dK| {np.abs(k-k_s).max():.1e}"
            print(f"  {op:7s} {scr:7s} {dt:8.1f}s{extra}", flush=True)
    print(f"  erfc-csb / coulomb-schwarz time: {dt/ref['coulomb'][0]:.3f}", flush=True)


if __name__ == "__main__":
    main()
