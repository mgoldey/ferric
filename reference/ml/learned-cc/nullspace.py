"""Numerical derivation of the two-electron-exactness subspace of the diagram weights.

For every two-electron Hamiltonian CCSD is exact, so at its (exact) amplitudes
R_rest + sum_d w_d Q_d = 0 must hold element-wise.  Stack that over many random general
spin-orbital Hamiltonians and physical H2/HeH+/He ones, take the SVD of the Q_d matrix: the
null space is the set of weight directions that never change a two-electron answer.
Run: python nullspace.py
"""

import numpy as np, sys
import lcc
from lcc import Ham, residuals, solve, NC


def random_ham(rng, n=8, no=2, gap=1.0, scale=0.25):
    h = rng.normal(size=(n, n)) * scale * 0.3
    h = h + h.T + np.diag(np.arange(n) * gap - 2.0 * (np.arange(n) < no))
    B = rng.normal(size=(6, n, n)) * scale
    B = B + B.transpose(0, 2, 1)
    chem = np.einsum("Ppr,Pqs->prqs", B, B)  # (pr|qs)
    d = chem.transpose(0, 2, 1, 3).copy()  # <pq|rs>=(pr|qs)
    d = np.einsum("prqs->pqrs", chem)  # d[p,q,r,s]=(pr|qs)
    return Ham(h, d, no)


def pieces(H, out):
    ecorr, R1, R2, Q = residuals(
        H, out["t1"], out["t2"], np.zeros(NC), None, want_classes=True
    )
    return R2, Q, R1


def stack(hams):
    rows, rhs, r1 = [], [], 0.0
    for H in hams:
        out = solve(H, tol=1e-13, maxit=500)
        if not out["converged"]:
            continue
        Rrest, Q, R1 = pieces(H, out)
        # also check exactness vs 2e determinant FCI energy
        rows.append(np.stack([q.ravel() for q in Q], 1))
        rhs.append(-Rrest.ravel())
    return np.vstack(rows), np.concatenate(rhs)


def fci2(H):
    """Exact 2-electron ground state energy of H (general spin-orbital)."""
    n = H.n
    pairs = [(p, q) for p in range(n) for q in range(p + 1, n)]
    idx = {pq: k for k, pq in enumerate(pairs)}
    M = np.zeros((len(pairs), len(pairs)))
    g = H.g
    for a, (p, q) in enumerate(pairs):
        for b, (r, s) in enumerate(pairs):
            v = g[p, q, r, s]
            if q == s:
                v += H.h[p, r]
            if q == r:
                v -= H.h[p, s]
            if p == s:
                v -= H.h[q, r]
            if p == r:
                v += H.h[q, s]
            M[a, b] = v
    return np.linalg.eigvalsh(0.5 * (M + M.T))[0]


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    hams = [random_ham(rng, n=int(rng.integers(6, 11))) for _ in range(12)]
    # CCSD(w=1) vs exact 2e energy
    for H in hams[:6]:
        out = solve(H, tol=1e-13, maxit=500)
        if not out["converged"]:
            continue
        print("2e check: E_cc - E_fci =", out["e"] + H.e0 - fci2(H))
    A, b = stack(hams)
    print("rows", A.shape)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    print("singular values:", S)
    w, res, rk, sv = np.linalg.lstsq(A, b, rcond=1e-10)
    print("rank", rk, " lstsq w =", w, " resid", np.linalg.norm(A @ w - b))
    null = Vt[S < 1e-8 * S[0]]
    print("null space dim", len(null))
    print(np.round(null, 6))
    np.save("nullspace_basis.npy", null)
