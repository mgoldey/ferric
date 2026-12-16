"""A cheap def2-SVP density for timing only: converged RHF/STO-3G occupied
orbitals, projected into def2-SVP (C = S^-1 S_x C_sto) and S-orthonormalized
(Loewdin), so D = 2 C C^T is idempotent and as local as a gapped chain's.

    projected_density.py N   ->  .cache/Dproj_C{N}.npy
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sl

import ferric

n = int(sys.argv[1])
mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{n}.xyz")
sto, svp = ferric.BasisSet.bundled("sto-3g"), ferric.BasisSet.bundled("def2-svp")
t = time.perf_counter()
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
out = Path("/home/user/ferric/prototypes/beyond_k/.cache") / f"Dproj_C{n}.npy"
np.save(out, D)
print(f"C{n}: STO-3G RHF E={r.energy:.6f} conv={r.converged}; projected nocc={nocc} "
      f"|DSD/2-D|={np.abs(D @ S @ D / 2 - D).max():.1e} {time.perf_counter() - t:.0f}s -> {out}")
