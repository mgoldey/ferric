"""Goal 4: single-thread timing of the fitted LR build vs exact erf link_k, same process,
back to back, at the cached converged densities. Fitted = df_jk setup (3-index + erf metric +
dressing) + one K(D); in an SCF the setup is paid once and K(D) every iteration."""
import argparse
import sys
import time

import numpy as np

import family
from family import OMEGA, ROOT, Case, e_of, family_basis

sys.path.insert(0, str(ROOT / "prototypes/lr_grid"))
from lr_basis import omega_basis  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, nargs="+", default=[8, 12, 16, 20])
ap.add_argument("--levels", nargs="+", default=["1"])
ap.add_argument("--budget", type=float, default=3.0)
a = ap.parse_args()
for n in a.n:
    c = Case(f"alkane_{n}", budget=a.budget, jkfit=False)
    t = time.perf_counter()
    k, st = c.ints.link_k(c.D, operator="erf", omega=OMEGA, thresh=1e-11, screening="csb")
    tx = time.perf_counter() - t
    print(f"C{n:<3} nao {c.ao.n_functions(c.mol)}  exact link_k(erf, 1e-11) {tx:7.1f}s  "
          f"{st['quartets']} quartets", flush=True)
    for lev in a.levels:
        zs = c.mol.atomic_numbers()
        aux = omega_basis(zs) if lev == "recipe" else family_basis(zs, int(lev))
        t0 = time.perf_counter()
        jk = c.ints.df_jk(aux, operator="erf", omega=OMEGA, memory_budget_gb=a.budget)
        t1 = time.perf_counter()
        kf = np.asarray(jk.k(c.D))
        t2 = time.perf_counter()
        kf2 = np.asarray(jk.k(c.D))
        t3 = time.perf_counter()
        de = (e_of(c.D, kf) - c.e_exact) * 1e6
        print(f"C{n:<3} {lev:>6} naux {aux.n_functions(c.mol):5d} setup {t1 - t0:7.1f}s  "
              f"K {t2 - t1:6.1f}s  K again {t3 - t2:6.1f}s  dE {de:.4f} uEh", flush=True)
        del jk, kf, kf2
