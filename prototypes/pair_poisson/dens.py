"""RHF/def2-SVP density for W64 (the only one missing), same recipe as hpx/systems.py.

Two stages, each cached, because a reboot killed a 2.5 h cold exact SCF:
  1. exact direct J + COSX K SCF from lr_local_k's STO-3G-projected density (dm0: the default
     guess builds a 68 GB DF tensor at W64) -> .cache/D_W64_cosx.npy
  2. the exact SCF of hpx/systems.py (eri=direct, k_builder=link, density_conv 1e-7) with
     dm0 = stage 1, which only shortens the iteration count -> .cache/D_W64.npy
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import ferric
import systems

HERE = Path(__file__).parent


def main(name="W64"):
    mol, bs = systems.molecule(name), systems.basis()
    nocc = sum(mol.atomic_numbers()) // 2
    f1 = HERE / ".cache" / f"D_{name}_cosx.npy"
    if not f1.exists():
        t = time.perf_counter()
        r = ferric.run_rhf(mol, bs, density_conv=1e-6, eri="direct", df_j_aux="", df_k_aux="",
                           k_builder="cosx", memory_budget_gb=3.0,
                           dm0=np.load(systems.LK / f"Dwater_{name[1:]}_proj.npy"))
        C = np.asarray(r.mo_coefficients())[:, :nocc]
        np.save(f1, 2 * C @ C.T)
        print(f"{name} stage 1 (direct J + COSX K): E={r.energy:.8f} conv={r.converged} "
              f"{time.perf_counter()-t:.0f}s", flush=True)
    t = time.perf_counter()
    r = ferric.run_rhf(mol, bs, density_conv=1e-7, energy_conv=1e-8, eri="direct", df_j_aux="", df_k_aux="",
                       k_builder="link", dm0=np.load(f1))
    C = np.asarray(r.mo_coefficients())[:, :nocc]
    eps = np.asarray(r.orbital_energies())
    print(f"{name}: RHF E={r.energy:.8f} conv={r.converged} gap={eps[nocc]-eps[nocc-1]:.3f} "
          f"iters={getattr(r, 'iterations', '?')} {time.perf_counter()-t:.0f}s dm0=stage1",
          flush=True)
    np.save(HERE / ".cache" / f"D_{name}.npy", 2 * C @ C.T)


if __name__ == "__main__":
    main(*sys.argv[1:])
