"""PySCF pbc.dft range-separated meta-GGA reference (issue #492) on the 4-hydrogen
triclinic cell: xc = HYB_MGGA_XC_LC_TMLYP (libxc: long-range-corrected
tau-dependent LYP exchange-correlation, omega 0.28, alpha 1, beta -1, no VV10).

Same cell, basis and integration settings as scripts/gen_pyscf_pbc_mgga_refs.py
(TRI_A / TRI_ATOMS of crates/ferric-pbc/tests/common, STO-3G, AFTDF +
UniformGrids 61^3, exxdiv='ewald', conv_tol 1e-12, cell.precision 1e-13). Runs
the single-Gamma-point pbc.dft.RKS and pbc.dft.KRKS at the gamma-centred 1x1x1
and 1x1x2 meshes. Prints a Rust const table.

Usage: OPENBLAS_NUM_THREADS=1 python -u scripts/gen_pyscf_pbc_rsh_mgga_refs.py
"""

import pyscf
from pyscf.dft import libxc

from gen_pyscf_pbc_mgga_refs import run, run_gamma

XC = "HYB_MGGA_XC_LC_TMLYP"

if __name__ == "__main__":
    print("pyscf", pyscf.__version__, "libxc", libxc.__version__, flush=True)
    print(f'    ("{XC}", {run_gamma(XC):.12f}),  # pbc.dft.RKS at Gamma', flush=True)
    for nk in ([1, 1, 1], [1, 1, 2]):
        print(f'    ("{XC}", {nk}, {run(XC, nk):.12f}),', flush=True)
