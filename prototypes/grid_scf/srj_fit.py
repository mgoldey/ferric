"""Short-range Coulomb J by density fitting in the erfc metric, at a converged HF density.

The erfc kernel is short-ranged, so the metric (P|erfc|Q) and the 3c tensor are sparse:
a robust (variational) fit in that metric should be local. Measures:
  - energy error of the fitted E_J^SR (always >= 0 below exact for a robust fit? we report sign)
  - max |J_fit - J_exact|
  - metric sparsity, condition number, and how fast the inverse metric decays with distance
usage: srj_fit.py N... --omega 0.3 --aux def2-universal-jkfit
"""
import argparse, json, sys
import numpy as np
import ferric
from grid_scf import System, load

ap = argparse.ArgumentParser()
ap.add_argument("n", nargs="+")
ap.add_argument("--omega", type=float, nargs="+", default=[0.3])
ap.add_argument("--aux", default="def2-universal-jkfit")
a = ap.parse_args()
bs = ferric.BasisSet.bundled("def2-svp"); aux = ferric.BasisSet.bundled(a.aux)
for name in a.n:
    mol = load(name)
    s = System(mol, bs, a.omega[0])
    r, D = s.scf("exact")
    for w in a.omega:
        Jex = np.asarray(s.ints.jk(D, operator="erfc", omega=w)[0])
        M = np.asarray(s.ints.eri2(aux, operator="erfc", omega=w))
        B = np.asarray(s.ints.eri3(aux, operator="erfc", omega=w))
        g = np.einsum("pmn,mn->p", B, D)
        c = np.linalg.solve(M, g)
        Jfit = np.einsum("pmn,p->mn", B, c)
        Eex, Efit = 0.5 * np.vdot(D, Jex), 0.5 * np.vdot(D, Jfit)
        ev = np.linalg.eigvalsh(M)
        # inverse-metric decay: |Minv_PQ| vs distance between aux centres
        Mi = np.linalg.inv(M)
        # aux centres via eri3_block indices is heavy; use shell_offsets of a ferric AoIntegrals on aux
        out = dict(mol=name, omega=w, naux=M.shape[0], nao=s.nao,
                   dE_uEh=(Efit - Eex) * 1e6, max_dJ=float(np.abs(Jfit - Jex).max()),
                   metric_nnz_1e10=float((np.abs(M) > 1e-10).mean()),
                   minv_nnz_1e8=float((np.abs(Mi) > 1e-8 * np.abs(Mi).max()).mean()),
                   b_nnz_1e10=float((np.abs(B) > 1e-10).mean()),
                   cond=float(ev[-1] / ev[0]))
        print(json.dumps(out), flush=True)
