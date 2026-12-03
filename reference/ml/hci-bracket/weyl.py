"""Rigorous (Weyl) route to a lower bound on E1: |lambda_i(H) - lambda_i(D)| <= w, D = PHP + QHQ,
w = ||PHQ||_2.  Prints w next to the FCI gap E1 - E0 for the latest selected space of SYSTEM."""
import sys
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from fci_core import Space, integrals

name = sys.argv[1]
S = Space(*integrals(name))
z = np.load(f"cache/state_{name}.npz")
mask = z["mask"]
lam = np.load(f"cache/oracle_{name}.npz")["w"]
idx = np.flatnonzero(mask)
buf = np.zeros(S.N)


def mv(x):
    buf[:] = 0
    buf[idx] = x
    y = S.sigma(buf.reshape(S.ns, S.ns)).ravel()
    y[idx] = 0.0                      # Q H P x
    y2 = S.sigma(y.reshape(S.ns, S.ns)).ravel()   # H Q H P x
    return y2[idx]                    # P H Q H P x


op = LinearOperator((len(idx), len(idx)), matvec=mv, dtype=float)
w2 = eigsh(op, k=1, which="LA", tol=1e-6, v0=z["psi"][idx] + 1e-8)[0][0]
print(f"{name}: nS={len(idx)} w=||PHQ||={np.sqrt(w2):.4f} Eh, FCI gap E1-E0={lam[1]-lam[0]:.4f} Eh")
