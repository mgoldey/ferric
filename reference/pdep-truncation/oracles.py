import sys

sys.path.insert(
    0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))
)
from lib import *
import ferric, time

d = prepare(WATER, tag="h2o")
b = blocks(d)
print(b["Bov"].shape, d["e_scf"])
ed, ex, et = mp2_parts(b["Bov"], b["eo"], b["ev"])
print(ed, ex, et)
for n, s in ((32, 1.0), (48, 1.0), (64, 1.0), (64, 0.5), (96, 1.0)):
    c = RpaCache(b["Bov"], b["eo"], b["ev"], n, s)
    print(n, s, c.rpa(), c.ring2(), c.ring2() - ed)
mol = Molecule.from_xyz_string(xyz(WATER))
bs = BasisSet.bundled("cc-pvdz")
aux = BasisSet.bundled("cc-pvdz-ri")
dr = ferric.run_drpa(mol, bs, aux)
print({k: v for k, v in dr.items() if k != "certificate"})
r = ferric.run_rhf(mol, bs)
rm = ferric.response_modes(mol, bs, aux, r, n_modes=84, omega=0.0)
X0 = X_omega(b["Bov"], b["eo"], b["ev"], 0.0)
w, U = leading_eigvecs(X0)
print(abs((rm.eigenvalues - 1) - w).max())
c = rm.coefficients
V = d["Vh"] @ d["Vh"]
print(
    abs(c.T @ V @ c - np.eye(84)).max(),
    "overlap",
    np.abs(np.diag(U.T @ d["Vh"] @ c)).min(),
)
m2 = ferric.run_rimp2(mol, bs, aux).mp2_corr
m3 = ferric.run_mp3(mol, bs, aux).e_mp2
print(
    "ORACLE MP2: mine",
    ed + ex,
    "run_rimp2",
    m2,
    "diff",
    ed + ex - m2,
    "| run_mp3 e_mp2 diff",
    ed + ex - m3,
)
cc = RpaCache(b["Bov"], b["eo"], b["ev"], 48)
print(
    "ORACLE dRPA: mine",
    cc.rpa(),
    "run_drpa",
    dr["e_corr"],
    "diff",
    cc.rpa() - dr["e_corr"],
)
