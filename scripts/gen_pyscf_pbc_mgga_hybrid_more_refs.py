"""PySCF pbc.dft M06-2X and r2SCAN0 references (mgoldey/ferric#731, "energies
first" for the other hybrid meta-GGAs, closed shell).

Same cell, basis and integration settings as scripts/gen_pyscf_pbc_mgga_hybrid_refs.py
(the 4-hydrogen triclinic cell of crates/ferric-pbc/tests/common, STO-3G, AFTDF
+ UniformGrids 61^3, exxdiv='ewald', conv_tol 1e-12, cell.precision 1e-13):
the single-Gamma-point pbc.dft.RKS and the gamma-centred pbc.dft.KRKS 1x1x1 and
1x1x2 meshes, xc = M062X (libxc HYB_MGGA_X_M06_2X + MGGA_C_M06_2X, a = 0.54)
and R2SCAN0 (libxc HYB_MGGA_XC_R2SCAN0, a = 0.25). The exchange fractions are
read from PySCF's own `rsh_and_hybrid_coeff` and recorded in the file.

Usage: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u \
           scripts/gen_pyscf_pbc_mgga_hybrid_more_refs.py [out.json]
Each SCF takes minutes (the 1x1x2 rows longer); the six rows run in a pool of
two. A run always replaces the whole file (the versions are recorded once).
"""

import json
import sys
from multiprocessing import Pool

import numpy as np
import pyscf
from pyscf.dft import numint

from gen_pyscf_pbc_mgga_refs import run, run_gamma

XCS = {"M06_2X": "M062X", "r2SCAN0": "R2SCAN0"}
KMESHES = ([1, 1, 1], [1, 1, 2])


def key_of(job):
    xc_name, kmesh = job
    where = "Gamma RKS" if kmesh is None else "K" + "".join(map(str, kmesh)) + " KRKS"
    return f"{where} {xc_name}"


def run_row(job):
    xc_name, kmesh = job
    xc = XCS[xc_name]
    e = float(run_gamma(xc) if kmesh is None else run(xc, kmesh))
    print(f"{key_of(job)}: e_tot {e!r}", flush=True)
    return key_of(job), {"e_tot": e}


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else None
    jobs = [(x, k) for x in XCS for k in (None, *KMESHES)]
    with Pool(2) as p:
        rows = dict(p.map(run_row, jobs))
    ni = numint.NumInt()
    doc = {
        "pyscf_version": pyscf.__version__,
        "numpy_version": np.__version__,
        "cell": "4 H in the triclinic cell A = [[4.6,0,0],[0.9,4.3,0],[0.5,0.7,4.8]] Bohr, atoms "
        "(0.1,0.2,0.3),(0.1,0.2,1.7),(2.4,2.5,2.2),(3.6,2.9,2.6), STO-3G H "
        "(crates/ferric-pbc/tests/common TRI_A / TRI_ATOMS)",
        "settings": "pbc.dft.RKS (Gamma) and KRKS (gamma-centred 1x1x1, 1x1x2), AFTDF + "
        "UniformGrids 61^3, exxdiv ewald, conv_tol 1e-12, cell.precision 1e-13",
        "exact_exchange_fraction": {
            name: ni.rsh_and_hybrid_coeff(xc)[1] for name, xc in XCS.items()
        },
        "generator": "scripts/gen_pyscf_pbc_mgga_hybrid_more_refs.py",
        "unit": "Hartree",
        "rows": dict(sorted(rows.items())),
    }
    if out:
        with open(out, "w") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
        print("wrote", out)
