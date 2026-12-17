"""Converge RHF (direct ERIs, LinK) and save the AO density: dump_density.py XYZ OUT.npy [basis]"""

import sys
import time

import numpy as np
import ferric

xyz, out = sys.argv[1], sys.argv[2]
basis = sys.argv[3] if len(sys.argv) > 3 else "def2-svp"
mol = ferric.Molecule.from_xyz(xyz)
t = time.perf_counter()
r = ferric.run_rhf(mol, ferric.BasisSet.bundled(basis), density_conv=1e-6, energy_conv=1e-7,
                   eri="direct", k_builder="link", df_guess=False)
np.save(out, np.asarray(r.density() if callable(r.density) else r.density))
print(f"DUMP {xyz} atoms={mol.natoms()} it={r.iterations} conv={r.converged} "
      f"E={r.energy:.8f} {time.perf_counter()-t:.0f}s", flush=True)
