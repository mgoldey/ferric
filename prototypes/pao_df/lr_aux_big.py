"""Trimmed long-range fit at sizes where the full fit no longer fits in memory.

1. wB97X/def2-SVP SCF with exact SR exchange (LinK+CSB) and the LR exchange
   fitted with the trimmed (exponent <= cut) def2-universal-jkfit, under a
   memory budget (ferric moves J to Split-RI-J and spills fit tensors when
   they do not fit).
2. At the converged density, the LR exchange energy E = -1/4 tr(D K_erf(D))
   exactly (LinK + CSB on erf) and fitted with the same trimmed basis. Their
   difference is the fit error; at C4 and C20 it equals the SCF energy change
   against the full fit (lr_aux_scf.py).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import ferric

from lr_aux import C_LR, OMEGA, ROOT, XC, trimmed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--cut", type=float, default=1.0)
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--thresh", type=float, default=1e-11)
    args = ap.parse_args()
    mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/alkane_{args.n}.xyz"))
    bs = ferric.BasisSet.bundled("def2-svp")
    aux, n_aux = trimmed(mol, args.cut, 9)
    print(f"C{args.n}: {bs.n_functions(mol)} AOs, LR fit exp<={args.cut}: {n_aux} fns", flush=True)
    t = time.perf_counter()
    r = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", screening="csb", df_k_aux=aux,
                       memory_budget_gb=args.budget)
    print(f"SCF: E = {r.energy:.10f}  iters {r.iterations}  {time.perf_counter() - t:.1f}s",
          flush=True)
    d = np.asarray(r.density())
    ints = ferric.AoIntegrals(mol, bs)
    t = time.perf_counter()
    k_ex, st = ints.link_k(d, operator="erf", omega=OMEGA, thresh=args.thresh, screening="csb")
    e_ex = -0.25 * C_LR * float(np.sum(d * k_ex))
    print(f"exact erf K (LinK+CSB, {args.thresh:g}): E_LR = {e_ex:.10f}  "
          f"{st['quartets']} quartets  {time.perf_counter() - t:.1f}s", flush=True)
    t = time.perf_counter()
    k_fit = ints.df_jk(aux, operator="erf", omega=OMEGA, memory_budget_gb=args.budget).k(d)
    e_fit = -0.25 * C_LR * float(np.sum(d * k_fit))
    print(f"fitted erf K: E_LR = {e_fit:.10f}  {time.perf_counter() - t:.1f}s")
    print(f"fit error {(e_fit - e_ex) * 1e6:.3f} uEh  ({(e_fit - e_ex) * 1e6 / args.n:.4f} per C), "
          f"max|dK| {np.abs(k_fit - k_ex).max():.2e}")


if __name__ == "__main__":
    main()
