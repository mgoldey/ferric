"""PySCF reference for examples/python/ccd_from_blocks.py.

``pyscf.cc.ccd.CCD`` (PySCF's closed-shell CCD: ``rccsd.update_amps`` with t1 = 0) on a
tight exact-J/K RHF, all electrons, exact four-centre integrals: the anchor
for the port's ``exact_factor`` route. The orbital basis is ferric's bundled
BSE JSON handed to PySCF (``ferric_basis``). Each code converges its own SCF.

Usage: python scripts/gen_pyscf_ccd_from_blocks_refs.py
Writes testdata/reference/ccd_from_blocks_pyscf.json
"""

import json
import os
import sys

from pyscf import scf
from pyscf.cc.ccd import CCD

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_pyscf_block_ports_refs import ROOT, converged  # noqa: E402
from gen_pyscf_block_ports_set2_refs import molecule  # noqa: E402

OUT = os.path.join(ROOT, "testdata", "reference", "ccd_from_blocks_pyscf.json")
BASIS = "6-31g"


def ccd(name: str) -> dict:
    mf = converged(scf.RHF(molecule(name, BASIS)))
    solver = CCD(mf)
    solver.conv_tol = 1e-12
    solver.conv_tol_normt = 1e-10
    solver.max_cycle = 200
    solver.kernel()
    assert solver.converged
    return {"basis": BASIS, "e_hf": float(mf.e_tot), "e_ccd": float(solver.e_corr)}


def main() -> None:
    out = {name: ccd(name) for name in ("water", "nh3")}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
