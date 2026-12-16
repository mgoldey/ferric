"""RHF/def2-SVP density for W64 (the only one missing), same recipe as hpx/systems.py.

Warm-started from lr_local_k's STO-3G-projected W64 density (dm0), which changes only the
iteration count, not the converged density. Writes .cache/D_W64.npy.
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
    out = HERE / ".cache" / f"D_{name}.npy"
    mol, bs = systems.molecule(name), systems.basis()
    dm0 = None
    proj = systems.LK / f"Dwater_{name[1:]}_proj.npy"
    if proj.exists():
        dm0 = np.load(proj)
    t = time.perf_counter()
    r = ferric.run_rhf(mol, bs, density_conv=1e-7, energy_conv=1e-8, eri="direct",
                       k_builder="link", dm0=dm0)
    nocc = sum(mol.atomic_numbers()) // 2
    C = np.asarray(r.mo_coefficients())[:, :nocc]
    eps = np.asarray(r.orbital_energies())
    print(f"{name}: RHF E={r.energy:.8f} conv={r.converged} gap={eps[nocc]-eps[nocc-1]:.3f} "
          f"{time.perf_counter()-t:.0f}s dm0={'proj' if dm0 is not None else 'none'}", flush=True)
    np.save(out, 2 * C @ C.T)


if __name__ == "__main__":
    main(*sys.argv[1:])
