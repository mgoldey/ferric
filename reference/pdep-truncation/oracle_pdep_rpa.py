"""oracle: ferric's native truncated PDEP-RPA (static eigenbasis, trunc_thresh) == dRPA with B projected on the same
static PDEP modes (my numpy), as an energy DIFFERENCE to the untruncated run so the quadrature error cancels."""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
import ferric

d = prepare(WATER, "cc-pvdz", tag="h2o_cc-pvdz")
b = blocks(d)
mol = Molecule.from_xyz_string(xyz(WATER))
bs = BasisSet.bundled("cc-pvdz")
aux = BasisSet.bundled("cc-pvdz-ri")
c = RpaCache(b["Bov"], b["eo"], b["ev"], n=64)
U = leading_eigvecs(weighted_gram(b["Bov"], b["eo"], b["ev"], 1))[1]
full = ferric.run_pdep_rpa(mol, bs, aux, trunc_thresh=0.0)
print(
    "full: n",
    full.n_eigenpotentials,
    "e_rpa",
    full.e_rpa,
    "route",
    full.route,
    "| my full",
    c.rpa(),
    "ferric drpa -0.23118248880595968",
)
for th in (None, 1e-2, 1e-3, 1e-4, 1e-5):
    r = (
        ferric.run_pdep_rpa(mol, bs, aux, trunc_thresh=th)
        if th is not None
        else ferric.run_pdep_rpa(mol, bs, aux)
    )
    M = r.n_eigenpotentials
    mine = c.rpa(U[:, :M]) - c.rpa()
    print(
        "trunc_thresh",
        th,
        "M",
        M,
        "ferric dE",
        r.e_rpa - full.e_rpa,
        "mine dE",
        mine,
        "diff",
        (r.e_rpa - full.e_rpa) - mine,
    )
