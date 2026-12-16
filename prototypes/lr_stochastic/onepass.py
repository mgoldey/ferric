"""Real wB97X SCF with a CRUDE long-range fit, plus one fine LR energy evaluation at the end.

The control variate in its deterministic limit: converge the SCF with the cheap
LR fitting basis (exponent <= 0.3: 17-18% of def2-universal-jkfit, ~1.3 mEh error),
then add  E_LR,fine[D] - E_LR,cheap[D]  once, at the converged density. Because the
SCF is variational, the density error costs only second order. Compared with an SCF
whose LR fit is the fine basis itself.

E_LR,X[D] = -1/4 c_LR tr(D K_X(D)) = -c_LR sum_P sum_ij (B^P_ij)^2 (c_LR = 1, wB97X),
with B^P_ij from ferric df_mo over the converged occupied orbitals (streamed).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

import ferric
from setup import system

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pao_df"))
from lr_aux import OMEGA, XC, trimmed  # noqa: E402


def occ(ints, d):
    s = ints.overlap()
    lam, v = eigh(s @ d @ s, s)
    nocc = ints.nelec // 2
    return v[:, -nocc:] * np.sqrt(np.clip(lam[-nocc:], 0, None) / 2.0)


def e_lr(ints, aux, c):
    e = 0.0
    for _, _, blk in ints.df_mo_batches(aux, c, c, max_gb=0.8, operator="erf", omega=OMEGA):
        e -= float(np.sum(np.asarray(blk) ** 2))
    return e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--fine", type=float, default=1e9)
    ap.add_argument("--cheap", type=float, nargs="+", default=[0.3, 0.6])
    args = ap.parse_args()
    mol, bs, ints = system(args.n)
    fine, nf = trimmed(mol, args.fine, 9)
    print(f"C{args.n}: fine LR fit = exponent <= {args.fine:g} ({nf} fns)")
    t = time.perf_counter()
    r = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", screening="csb", df_k_aux=fine)
    e_ref = r.energy
    print(f"  fine SCF: E = {e_ref:.10f}, {r.iterations} it, {time.perf_counter()-t:.0f}s",
          flush=True)
    for cut in args.cheap:
        cheap, nc = trimmed(mol, cut, 9)
        t = time.perf_counter()
        rc = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", screening="csb", df_k_aux=cheap)
        t_scf = time.perf_counter() - t
        c = occ(ints, np.asarray(rc.density()))
        t = time.perf_counter()
        corr = e_lr(ints, fine, c) - e_lr(ints, cheap, c)
        t_corr = time.perf_counter() - t
        print(f"  cheap <= {cut:g} ({nc} fns): SCF err {1e6*(rc.energy-e_ref):10.3f} uEh,"
              f" + one fine LR energy: err {1e6*(rc.energy+corr-e_ref):8.4f} uEh"
              f"  ({rc.iterations} it, SCF {t_scf:.0f}s, correction {t_corr:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
