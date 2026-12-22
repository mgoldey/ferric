"""PySCF pbc.dft SCAN0 / TPSSh references (issue #492) on the 4-hydrogen triclinic cell.

Same cell, basis and integration settings as scripts/gen_pyscf_pbc_mgga_refs.py
(TRI_A / TRI_ATOMS of crates/ferric-pbc/tests/common, STO-3G, AFTDF +
UniformGrids 61^3, exxdiv='ewald', conv_tol 1e-12, cell.precision 1e-13).
Runs the single-Gamma-point pbc.dft.RKS and the pbc.dft.KRKS at the
gamma-centred 1x1x1 and 1x1x2 meshes for the global hybrid meta-GGAs SCAN0
(HYB_MGGA_X_SCAN0 + MGGA_C_SCAN, a = 0.25) and TPSSh (HYB_MGGA_XC_TPSSH,
a = 0.10). Prints a Rust const table.

Usage: OPENBLAS_NUM_THREADS=1 python scripts/gen_pyscf_pbc_mgga_hybrid_refs.py
"""

import pyscf
from pyscf.dft import libxc

from gen_pyscf_pbc_mgga_refs import run, run_gamma

if __name__ == "__main__":
    print("pyscf", pyscf.__version__, "libxc", libxc.__version__)
    for xc in ("SCAN0", "TPSSH"):
        print(f'    ("{xc}", {run_gamma(xc):.12f}),  # pbc.dft.RKS at Gamma')
        for nk in ([1, 1, 1], [1, 1, 2]):
            print(f'    ("{xc}", {nk}, {run(xc, nk):.12f}),')
