"""PySCF reference for examples/python/tdhf_from_blocks.py.

The five lowest singlet and triplet TDHF (full RPA, no TDA) excitation
energies of PySCF's ``tdscf.TDHF`` on a tight exact-J/K RHF, exact four-centre
integrals, all electrons: the anchor for the port's ``exact_factor`` route.
The orbital basis is ferric's bundled BSE JSON handed to PySCF. Each code
converges its own SCF.

Usage: python scripts/gen_pyscf_tdhf_from_blocks_refs.py
Writes testdata/reference/tdhf_from_blocks_pyscf.json
"""

import json
import os
import sys

from pyscf import scf, tdscf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_pyscf_block_ports_refs import ROOT, converged  # noqa: E402
from gen_pyscf_block_ports_set2_refs import molecule  # noqa: E402

OUT = os.path.join(ROOT, "testdata", "reference", "tdhf_from_blocks_pyscf.json")
BASIS = "6-31g"
NROOTS = 5


def tdhf(name: str) -> dict:
    mf = converged(scf.RHF(molecule(name, BASIS)))
    out = {"basis": BASIS, "e_hf": float(mf.e_tot)}
    for spin, singlet in (("singlet", True), ("triplet", False)):
        td = tdscf.TDHF(mf)
        td.singlet = singlet
        td.nstates = NROOTS
        td.conv_tol = 1e-12
        td.max_cycle = 200
        td.kernel()
        assert all(td.converged)
        out[spin] = [float(w) for w in td.e]
    return out


def main() -> None:
    out = {name: tdhf(name) for name in ("water", "nh3")}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
