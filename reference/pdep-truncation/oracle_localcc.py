"""oracle: CCD in a Boys-local occupied basis (non-diagonal Fock) == canonical CCD; PNO hook with tcut=0 == canonical."""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from pno import *
from cc import *
from ferric import AoIntegrals

atoms = WATER
d = prepare(atoms, "cc-pvdz", tag="h2o_cc-pvdz")
b = blocks(d)
mol = Molecule.from_xyz_string(xyz(atoms))
bs = BasisSet.bundled("cc-pvdz")
ao = AoIntegrals(mol, bs)
r = run_rhf(mol, bs)
C = r.mo_coefficients()
no = int(d["no"])
L = boys_localize(C[:, :no], ao.dipole())
Bl, Bll = local_blocks(L, b["Bov"], b["Boo"])
Floc = L.T @ np.diag(b["eo"]) @ L
e0 = CCD(b["Boo"], b["Bov"], b["Bvv"], b["eo"], b["ev"]).solve()
print("canonical", e0)
e1 = CCD(Bll, Bl, b["Bvv"], b["eo"], b["ev"], foo=Floc).solve()
print("local", e1, e1 - e0)
K = pair_integrals(Bl)
for tc in (0, 1e-8, 1e-6):
    pr = pno_bases(K, np.diag(Floc), b["ev"], tc)
    pn = {k: (p["X"], p["eps"]) for k, p in pr.items()}
    e2 = CCD(Bll, Bl, b["Bvv"], b["eo"], b["ev"], foo=Floc, pno=pn).solve()
    print("pno", tc, e2, e2 - e0, np.mean([p["n"] for p in pr.values()]))
