"""PySCF Gamma-point pbc.dft.UKS / pbc.dft.ROKS SCAN0 references on the polarized
H3 doublet (issue #492, global hybrid meta-GGA open-shell energy; pins for
crates/ferric-pbc/tests/pbc_mgga_hybrid_open.rs).

Same cell and settings as scripts/gen_pyscf_gamma_open_mgga_refs.py (three H in
the cubic a = 4 Bohr cell, doublet, STO-3G H, AFTDF + UniformGrids(61^3),
exxdiv 'ewald', conv_tol 1e-12, cell.precision 1e-12), xc = SCAN0
(HYB_MGGA_X_SCAN0 + MGGA_C_SCAN, a = 0.25). Each SCF takes minutes.

Usage: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -u \
           scripts/gen_pyscf_gamma_open_mgga_hybrid_refs.py [out.json]
"""

import json
import sys

import pyscf

from gen_pyscf_gamma_open_mgga_refs import run

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else None
    rows = {}
    for method in ("UKS", "ROKS"):
        e, exc = run(method, "SCAN0")
        rows[f"{method} SCAN0"] = {"e_tot": e, "e_xc": exc}
        print(f"{method} SCAN0: e_tot {e:.12f} e_xc {exc:.12f}", flush=True)
    doc = {
        "pyscf_version": pyscf.__version__,
        "cell": "H3 doublet (N_a=2, N_b=1) in the a = 4 Bohr cube, atoms "
        "(0.3,0.2,0.1),(0.3,0.2,1.5),(0.3,1.9,0.4), STO-3G H",
        "settings": "Gamma point, pbc.dft.UKS / pbc.dft.ROKS, AFTDF + UniformGrids "
        "61^3, exxdiv ewald, conv_tol 1e-12, cell.precision 1e-12",
        "generator": "scripts/gen_pyscf_gamma_open_mgga_hybrid_refs.py",
        "unit": "Hartree",
        "rows": rows,
    }
    if out:
        with open(out, "w") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
        print("wrote", out)
