"""LOCAL robust fit of short-range J (erfc metric) at a converged HF density.

Each AO pair on atoms (A, B) is fitted from the aux functions on atoms within r_dom bohr of
A or B (r_dom = 0: A and B only, PARI-like). Coefficients C (density-independent) come from
the LOCAL metric block. Dunlap's robust energy
    E = 1/2 [ 2 (rho|rho~) - (rho~|rho~) ]
is stationary in the fit error, so the error is second order; (rho|rho~) needs B = (P|mu nu)
and (rho~|rho~) = c^T M c, both through the SHORT-RANGE (sparse) erfc kernel.
    J = d E / d D = B^T c + C^T (B d) - C^T M c,  c = C d
r_dom -> infinity is the global fit (whose own error vs exact is the aux-basis error).
usage: srj_robust.py alkane_8 --rdom 0 2 4 6 10 --omega 0.3
"""
import argparse, json
import numpy as np
import ferric
from grid_scf import System, load

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("--omega", type=float, default=0.3)
ap.add_argument("--rdom", type=float, nargs="+", default=[0, 2, 4, 6, 10])
ap.add_argument("--aux", default="def2-universal-jkfit")
a = ap.parse_args()
bs = ferric.BasisSet.bundled("def2-svp"); aux = ferric.BasisSet.bundled(a.aux)
mol = load(a.name); s = System(mol, bs, a.omega); w = a.omega
r, D = s.scf("exact")
Jex = np.asarray(s.ints.jk(D, operator="erfc", omega=w)[0]); Eex = 0.5 * np.vdot(D, Jex)
M = np.asarray(s.ints.eri2(aux, operator="erfc", omega=w))
B = np.asarray(s.ints.eri3(aux, operator="erfc", omega=w))  # (P, mu, nu)
aat = np.asarray(ferric.AoIntegrals(mol, aux).ao_atoms()); oat = np.asarray(s.ints.ao_atoms())
nat = len(s.Z); R = s.R; dist = np.linalg.norm(R[:, None] - R[None], axis=-1)
cg = np.linalg.solve(M, np.einsum("pmn,mn->p", B, D))
Eglob = 0.5 * cg @ np.einsum("pmn,mn->p", B, D)
aos = [np.where(oat == A)[0] for A in range(nat)]
for rd in a.rdom:
    C = np.zeros_like(B); sizes = []
    for A in range(nat):
        for Bt in range(A + 1):
            dom_atoms = np.where((dist[A] <= rd + 1e-9) | (dist[Bt] <= rd + 1e-9))[0]
            P = np.where(np.isin(aat, dom_atoms))[0]; sizes.append(len(P))
            mu, nu = aos[A], aos[Bt]
            rhs = B[np.ix_(P, mu, nu)].reshape(len(P), -1)
            sol = np.linalg.solve(M[np.ix_(P, P)], rhs).reshape(len(P), len(mu), len(nu))
            C[np.ix_(P, mu, nu)] = sol
            if A != Bt:
                C[np.ix_(P, nu, mu)] = sol.transpose(0, 2, 1)
    c = np.einsum("pmn,mn->p", C, D); g = np.einsum("pmn,mn->p", B, D)
    E = 0.5 * (2 * c @ g - c @ M @ c)
    J = np.einsum("pmn,p->mn", B, c) + np.einsum("pmn,p->mn", C, g) - np.einsum("pmn,p->mn", C, M @ c)
    E_nonrobust = 0.5 * c @ g
    print(json.dumps(dict(mol=a.name, natom=nat, omega=w, r_dom=rd, mean_dom_aux=float(np.mean(sizes)),
                          naux=M.shape[0], err_uEh=(E - Eex) * 1e6, err_vs_global_uEh=(E - Eglob) * 1e6,
                          global_err_uEh=(Eglob - Eex) * 1e6, nonrobust_err_uEh=(E_nonrobust - Eex) * 1e6,
                          max_dJ=float(np.abs(J - Jex).max()),
                          dJdD_check=float(np.vdot(D, J) - 2 * E))), flush=True)
