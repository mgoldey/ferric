"""Whole-SCF test of a trimmed long-range fitting basis (needs ferric >= #790).

wB97X/def2-SVP with the short-range exchange exact (LinK + CSB) and only the
long-range (erf) exchange density-fitted with `df_k_aux`. The Coulomb fit
(`df_j_aux`) stays the full def2-universal-jkfit, so the only thing that
changes between rows is the long-range exchange fitting basis.
"""

from __future__ import annotations

import argparse
import time

import ferric

from lr_aux import AUX, ROOT, XC, trimmed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--basis", default="def2-svp")
    # (exponent cut, lmax); (1e9, 9) is the untrimmed basis rebuilt from JSON
    ap.add_argument("--trims", nargs="+", default=["1e9:9", "1:9", "1:2", "0.6:9"])
    args = ap.parse_args()
    mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/alkane_{args.n}.xyz"))
    bs = ferric.BasisSet.bundled(args.basis)
    n_full = ferric.BasisSet.bundled(AUX).n_functions(mol)
    print(f"C{args.n} {args.basis} {XC}: {bs.n_functions(mol)} AOs, {AUX} {n_full} fit fns")
    rows = [("bundled name", AUX, n_full)]
    for t in args.trims:
        cut, lmax = t.split(":")
        b, n = trimmed(mol, float(cut), int(lmax))
        rows.append((f"exp<={cut} l<={lmax}", b, n))
    ref = None
    print(f"{'LR fit basis':>18} {'fns':>6} {'frac':>5} {'E (Eh)':>18} {'dE (uEh)':>10} {'iters':>5} {'wall s':>7}")
    for label, aux, n in rows:
        t0 = time.perf_counter()
        r = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", screening="csb", df_k_aux=aux)
        wall = time.perf_counter() - t0
        e = r.energy
        ref = e if ref is None else ref
        print(f"{label:>18} {n:>6} {n / n_full:>5.2f} {e:>18.10f} {(e - ref) * 1e6:>10.2f} "
              f"{r.iterations:>5} {wall:>7.1f}", flush=True)


if __name__ == "__main__":
    main()
