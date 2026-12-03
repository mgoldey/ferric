import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from cc import *
import time, ferric

d = prepare(WATER, tag="h2o_cc-pvdz")
b = blocks(d)
d = prepare(WATER, "cc-pvdz", tag="h2o_cc-pvdz")
b = blocks(d)
t = time.time()
e = ccd_corr(b["Boo"], b["Bov"], b["Bvv"], b["eo"], b["ev"])
print("numpy CCD", e, time.time() - t)
mol = Molecule.from_xyz_string(xyz(WATER))
bs = BasisSet.bundled("cc-pvdz")
aux = BasisSet.bundled("cc-pvdz-ri")
c = ferric.run_ccd(mol, bs, aux)
print("ferric CCD", c.correlation_energy, "diff", e - c.correlation_energy)
