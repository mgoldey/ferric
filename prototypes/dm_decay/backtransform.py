"""Two follow-up measurements on the whitening transforms themselves:

 1. locality of the transform: max |T_mu,k| per atom-atom distance bin for T = S^-1/2 and
    T = L^-T (phi' = phi T), the number the earlier pao_df/psd_cut work quoted;
 2. what the truncation does back in the AO basis: drop elements of P below t in the whitened
    basis, transform D' = T P' T^T back, and count the AO elements of D' above 1e-6 / 1e-8
    (the AO integrals' sparsity is what plain LinK exploits).

  backtransform.py NAME XYZ [--basis def2-svp] [--order axis|morton]
"""
import argparse, json
from pathlib import Path

import ferric
import numpy as np
import scipy.linalg as sl

from dm_decay import atom_order, load, sym_inv_sqrt, HERE

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("xyz")
ap.add_argument("--basis", default="def2-svp"); ap.add_argument("--order", default="axis")
a = ap.parse_args()
mol, bs, ints, S, D = load(a.xyz, a.basis, str(HERE / ".cache" / f"D_{a.name}_{a.basis}.npy"))
xyz = np.array(mol.coords_bohr()); ao_atom = np.array(ints.ao_atoms()); nao = len(ao_atom)
dmat = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
nb = int(dmat.max()) + 2
Sh, Smh, _ = sym_inv_sqrt(S)
perm = np.concatenate([np.where(ao_atom == k)[0] for k in atom_order(xyz, a.order)])
Sp = S[np.ix_(perm, perm)]
L = np.linalg.cholesky(Sp)
Li = sl.solve_triangular(L, np.eye(nao), lower=True)
inv = np.argsort(perm)
Tc = Li.T  # in permuted order
out = {"name": a.name, "bins": {}, "back": {}}
def binmax(T, atoms):
    d = dmat[np.ix_(atoms, atoms)]
    idx = np.minimum(d.astype(int), nb - 1).ravel()
    m = np.zeros(nb); np.maximum.at(m, idx, np.abs(T).ravel()); return m.tolist()
out["bins"]["lowdin S^-1/2"] = binmax(Smh, ao_atom)
out["bins"]["cholesky L^-T"] = binmax(Tc, ao_atom[perm])
out["bins"]["S itself"] = binmax(S, ao_atom)
def stats(M, atoms):
    d = dmat[np.ix_(atoms, atoms)]
    r = {}
    for t in (1e-6, 1e-8):
        m = np.abs(M) > t
        r[str(t)] = {"per_row": float(m.sum(1).mean()), "reach": float(d[m].max())}
    return r
out["back"]["AO D"] = stats(D, ao_atom)
for nm, P, back, atoms in (("lowdin", Sh @ D @ Sh, lambda Q: Smh @ Q @ Smh, ao_atom),
                           ("chol", L.T @ D[np.ix_(perm, perm)] @ L,
                            lambda Q: (Li.T @ Q @ Li)[np.ix_(inv, inv)], ao_atom)):
    for t in (1e-5, 3e-5, 1e-4):
        Dt = back(np.where(np.abs(P) >= t, P, 0.0))
        out["back"][f"{nm} t={t:g}"] = stats(Dt, ao_atom)
        print(nm, t, out["back"][f"{nm} t={t:g}"], flush=True)
print("AO D", out["back"]["AO D"])
for k, v in out["bins"].items():
    print(k, " ".join(f"{x:.1e}" for x in v[::4]))
(HERE / "results" / f"backtransform_{a.name}_{a.basis}.json").write_text(json.dumps(out))
