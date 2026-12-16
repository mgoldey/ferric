"""Cost of ONE long-range electrostatics build on the grid, compiled (ferric's
AoIntegrals.grid_lr_coulomb), against the builders it would replace or pair with, at a
fixed density for alkane C_n / def2-SVP:

  grid_w0.3_h1.0, grid_w0.15_h2.0 : GridLrCoulomb set-up and one build(D) -> (M, E)
  srij                            : split RI-J (def2-universal-jkfit) set-up and one j(D)
  jk_erfc_csb                     : ints.jk(D, operator="erfc", omega=0.3, screening="csb"),
                                    the short-range J+K pass this route pairs with

The density is the timing density of prototypes/beyond_k/projected_density.py (converged
RHF/STO-3G occupied orbitals projected into def2-SVP, S-orthonormalized: idempotent and as
local as a gapped chain's); beyond_k measured that converged vs projected density moves
these timings by less than the machine noise. Cached in --cache.

usage: grid_bench.py N [N ...] [--skip jk,srij] [--reps 2]   -> JSON lines on stdout
Threads: set RAYON_NUM_THREADS / OPENBLAS_NUM_THREADS outside.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sl

import ferric

MOLDIR = "/home/user/ferric/testdata/molecules"


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def projected_density(n, cache: Path):
    path = cache / f"Dproj_C{n}.npy"
    if path.exists():
        return np.load(path), 0.0
    t = time.perf_counter()
    mol = ferric.Molecule.from_xyz(f"{MOLDIR}/alkane_{n}.xyz")
    sto, svp = ferric.BasisSet.bundled("sto-3g"), ferric.BasisSet.bundled("def2-svp")
    r = ferric.run_rhf(mol, sto, density_conv=1e-6, energy_conv=1e-7, eri="direct",
                       k_builder="link", df_guess=False)
    nocc = sum(mol.atomic_numbers()) // 2
    c_sto = np.asarray(r.mo_coefficients())[:, :nocc]
    ints = ferric.AoIntegrals(mol, svp)
    S = np.asarray(ints.overlap())
    C = sl.solve(S, np.asarray(ints.overlap_with(sto)) @ c_sto, assume_a="pos")
    w, U = np.linalg.eigh(C.T @ S @ C)
    C = C @ (U / np.sqrt(w)) @ U.T
    D = 2 * C @ C.T
    cache.mkdir(parents=True, exist_ok=True)
    np.save(path, D)
    return D, time.perf_counter() - t


def best(f, reps):
    out, tmin = None, float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        out = f()
        tmin = min(tmin, time.perf_counter() - t)
    return tmin, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int, nargs="+")
    ap.add_argument("--skip", default="")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--cache", default="/tmp/claude-0/-home-user/37b0fb18-072d-5ab7-963f-01d12f03848d/scratchpad/grid/cache")
    a = ap.parse_args()
    skip = set(a.skip.split(",")) - {""}
    bs = ferric.BasisSet.bundled("def2-svp")
    aux = ferric.BasisSet.bundled("def2-universal-jkfit")
    for n in a.n:
        D, t_dens = projected_density(n, Path(a.cache))
        mol = ferric.Molecule.from_xyz(f"{MOLDIR}/alkane_{n}.xyz")
        ints = ferric.AoIntegrals(mol, bs)
        base = dict(n=n, nao=ints.nao, threads=int(os.environ.get("RAYON_NUM_THREADS", "0")))
        for w, h in [(0.3, 1.0), (0.15, 2.0)]:
            t0 = time.perf_counter()
            g = ints.grid_lr_coulomb(w, h)
            t_setup = time.perf_counter() - t0
            t_build, (M, E) = best(lambda: g.build(D), a.reps)
            print(json.dumps(dict(base, what=f"grid_w{w}_h{h}", t_setup=t_setup, t_build=t_build,
                                  shape=g.shape, padded=g.padded_shape, n_pairs=g.n_pairs,
                                  mem_MB=g.memory_bytes / 1e6, E=E, rss_GB=rss_gb())), flush=True)
            del g, M
        if "srij" not in skip:
            t_setup, jb = best(lambda: ints.split_ri_j(aux), 1)
            t_build, _ = best(lambda: jb.j(D), 1)
            print(json.dumps(dict(base, what="srij", t_setup=t_setup, t_build=t_build,
                                  rss_GB=rss_gb())), flush=True)
            del jb
        if "jk" not in skip:
            t_build, _ = best(lambda: ints.jk(D, operator="erfc", omega=0.3, screening="csb"), 1)
            print(json.dumps(dict(base, what="jk_erfc_csb", t_build=t_build, rss_GB=rss_gb())),
                  flush=True)
