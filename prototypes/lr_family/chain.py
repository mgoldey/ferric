"""Extensivity: fitted-minus-exact erf exchange energy per atom along the alkane chain.

For each chain and each basis: error vs EXACT erf K (LinK+CSB, 1e-11) at a fixed
converged density, the aux size, and single-thread timings of the fitted LR
build (3-index + metric setup, then one K(D)) next to the exact link_k time.
"""
import argparse
import sys
import time

import numpy as np

import ferric
from family import OMEGA, ROOT, Case, e_of, family_basis

sys.path.insert(0, str(ROOT / "prototypes/lr_grid"))
from lr_basis import omega_basis  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, nargs="+", default=[4, 8, 12, 20])
ap.add_argument("--levels", nargs="+", default=["1", "2", "recipe"])
ap.add_argument("--m", default="1", help="family depth rule (M_RULE)")
ap.add_argument("--budget", type=float, default=3.0)
a = ap.parse_args()
import family  # noqa: E402
family.M_RULE = a.m
for n in a.n:
    c = Case(f"alkane_{n}", budget=a.budget, jkfit=False)
    na = c.mol.natoms()
    print(f"C{n}: {na} atoms, {c.ao.n_functions(c.mol)} AOs, exact link_k {c.t_exact:.1f}s "
          f"(cached run)", flush=True)
    for lev in a.levels:
        zs = c.mol.atomic_numbers()
        aux = omega_basis(zs) if lev == "recipe" else family_basis(zs, int(lev))
        t0 = time.perf_counter()
        jk = c.ints.df_jk(aux, operator="erf", omega=OMEGA, memory_budget_gb=a.budget)
        t1 = time.perf_counter()
        k = np.asarray(jk.k(c.D))
        t2 = time.perf_counter()
        de = (e_of(c.D, k) - c.e_exact) * 1e6
        print(f"  C{n:<3} m={a.m} {lev:>6}: naux {aux.n_functions(c.mol):5d}  dE {de:10.4f} uEh  "
              f"per atom {de / na:.5f}  per CH2 {de / n:.5f}  setup {t1 - t0:.1f}s  K {t2 - t1:.1f}s",
              flush=True)
        del jk, k
