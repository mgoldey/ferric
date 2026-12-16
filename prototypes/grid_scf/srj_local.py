"""Is the erfc-metric fit LOCAL? At a converged HF density:
  - |Minv_PQ| (normalised) against the distance between aux centres
  - conjugate gradients on M c = g with an atom-block Jacobi preconditioner:
    iterations to reach a given energy error (each iteration = one sparse M product)
usage: srj_local.py alkane_16 --omega 0.3
"""
import argparse, json
import numpy as np
import ferric
from grid_scf import System, load

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("--omega", type=float, default=0.3)
ap.add_argument("--aux", default="def2-universal-jkfit")
a = ap.parse_args()
bs = ferric.BasisSet.bundled("def2-svp"); aux = ferric.BasisSet.bundled(a.aux)
mol = load(a.name); s = System(mol, bs, a.omega); w = a.omega
r, D = s.scf("exact")
Jex = np.asarray(s.ints.jk(D, operator="erfc", omega=w)[0]); Eex = 0.5 * np.vdot(D, Jex)
M = np.asarray(s.ints.eri2(aux, operator="erfc", omega=w))
B = np.asarray(s.ints.eri3(aux, operator="erfc", omega=w))
g = np.einsum("pmn,mn->p", B, D); del B
atoms = np.asarray(ferric.AoIntegrals(mol, aux).ao_atoms()); R = s.R
c0 = np.linalg.solve(M, g); E0 = 0.5 * c0 @ g
Mi = np.linalg.inv(M); Mi /= np.abs(Mi).max()
dist = np.linalg.norm(R[atoms][:, None] - R[atoms][None], axis=-1)
bins = [(0, 3), (3, 6), (6, 10), (10, 15), (15, 20), (20, 30), (30, 60)]
decay = {f"{lo}-{hi}": float(np.abs(Mi[(dist >= lo) & (dist < hi)]).max()) for lo, hi in bins if ((dist >= lo) & (dist < hi)).any()}
Mn = np.abs(M) / np.abs(M).max()
mdec = {f"{lo}-{hi}": float(Mn[(dist >= lo) & (dist < hi)].max()) for lo, hi in bins if ((dist >= lo) & (dist < hi)).any()}
# block-Jacobi PCG
blocks = [np.where(atoms == A)[0] for A in range(len(R))]
Pinv = [np.linalg.inv(M[np.ix_(b, b)]) for b in blocks]
def prec(v):
    out = np.empty_like(v)
    for b, P in zip(blocks, Pinv):
        out[b] = P @ v[b]
    return out
c = np.zeros_like(g); res = g.copy(); z = prec(res); p = z.copy(); rz = res @ z; hist = []
for it in range(1, 301):
    Mp = M @ p; al = rz / (p @ Mp); c += al * p; res -= al * Mp
    E = 0.5 * c @ g  # CG energy rises monotonically to E0 (a lower bound on the fit energy)
    hist.append((it, (E - E0) * 1e6))
    if abs(E - E0) * 1e6 < 1e-4:
        break
    z = prec(res); rz2 = res @ z; p = z + rz2 / rz * p; rz = rz2
pick = {f"{t}": round(e, 6) for t, e in hist if t in (1, 2, 5, 10, 20, 30, 50, 100, 200, 300) or t == hist[-1][0]}
print(json.dumps(dict(mol=a.name, omega=w, naux=len(g), fit_err_uEh=(E0 - Eex) * 1e6,
                      Minv_max_by_dist_bohr=decay, M_max_by_dist_bohr=mdec,
                      pcg_iters_to_1e-4uEh=hist[-1][0], pcg_err_uEh=pick)), flush=True)
