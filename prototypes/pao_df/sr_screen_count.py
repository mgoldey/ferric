"""Count exchange shell quartets surviving LinK-style screening: Coulomb vs erfc.

A quartet term (mu nu|lam sig) D_{nu sig} -> K_{mu lam} is kept when
Q_{mu nu} Q_{lam sig} |D_{nu sig}| > thresh, with Q the Schwarz bound of the
operator (erfc is positive definite, so Cauchy-Schwarz holds). Counts are
ordered shell-index tuples, identical definition for both operators, so the
ratio is what matters. Also times AoIntegrals.jk (screened direct build) for
both operators at the converged RHF density, and reports the DF-K flop count.
"""

import argparse
import time

import numpy as np
import ferric

ANG = 1.0 / 0.529177210903


def count(q, dsh, thresh):
    n = q.shape[0]
    total = 0
    for nu in range(n):
        a = np.sort(q[:, nu])
        for sig in range(n):
            d = dsh[nu, sig]
            if d == 0.0:
                continue
            b = q[:, sig]
            b = b[b > 0]
            cut = thresh / (d * b)
            total += int(np.sum(n - np.searchsorted(a, cut, side="right")))
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz", nargs="+")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--omega", type=float, default=0.42, help="1/Angstrom")
    ap.add_argument("--thresh", type=float, nargs="+", default=[1e-10, 1e-8])
    ap.add_argument("--time", action="store_true")
    args = ap.parse_args()
    w = args.omega / ANG
    for path in args.xyz:
        mol = ferric.Molecule.from_xyz(path)
        bas = ferric.BasisSet.bundled(args.basis)
        t = time.perf_counter()
        res = ferric.run_rhf(mol, bas)
        t_scf = time.perf_counter() - t
        dm = np.asarray(res.density() if callable(res.density) else res.density)
        ints = ferric.AoIntegrals(mol, bas)
        off = list(ints.shell_offsets())
        off = off + [dm.shape[0]] if off[-1] != dm.shape[0] else off
        print("  tr(DS) =", round(float(np.trace(dm @ np.asarray(ints.overlap()))), 3), "nelec", mol.nelec())
        ns = len(off) - 1
        dsh = np.zeros((ns, ns))
        for i in range(ns):
            for j in range(ns):
                dsh[i, j] = np.abs(dm[off[i]:off[i + 1], off[j]:off[j + 1]]).max()
        qc = np.asarray(ints.schwarz("coulomb"))
        qs = np.asarray(ints.schwarz("erfc", w))
        nocc = mol.nelec() // 2
        print(f"{path.split('/')[-1]}: {mol.natoms()} atoms, "
              f"nao={dm.shape[0]}, shells={ns}, RHF {res.iterations} it {t_scf:.1f}s", flush=True)
        for th in args.thresh:
            cc, cs = count(qc, dsh, th), count(qs, dsh, th)
            print(f"  thresh {th:g}: coulomb {cc:.3e}  erfc {cs:.3e}  ratio {cs/cc:.3f}  "
                  f"(of {ns**4:.3e} all)", flush=True)
        if args.time:
            for op, om in (("coulomb", None), ("erfc", w)):
                t = time.perf_counter()
                ints.jk(dm, op, om, 1e-10)
                print(f"  jk {op}: {time.perf_counter()-t:.1f}s", flush=True)
        print(f"  nocc={nocc}", flush=True)


if __name__ == "__main__":
    main()
