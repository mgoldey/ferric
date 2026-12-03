"""Bracket evaluation, Lanczos/Gershgorin spectral bounds and the PCG trust-or-iterate gate."""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from ampbracket import fop, mdot, pdiag

UEH = 1e6


def lam_lanczos(S):
    """Smallest eigenvalue of P^-1/2 F P^-1/2 over the full o^2 v^2 space (Lanczos, tight tol)."""
    o, v = S.no, S.nv
    p = pdiag(S.foo, S.ev)
    ip = 1.0 / np.sqrt(p)

    def mv(x):
        t = x.reshape(o, o, v, v) * ip
        return (fop(t, S.foo, S.ev) * ip).reshape(-1)

    n = o * o * v * v
    w = eigsh(
        LinearOperator((n, n), matvec=mv, dtype=float),
        k=1,
        which="SA",
        tol=1e-8,
        ncv=24,
    )[0]
    return float(w[0])


def lam_gershgorin(S):
    """Rigorous lower bound on lambda_min(P^-1/2 F P^-1/2): 1 - max Gershgorin row radius."""
    p = pdiag(S.foo, S.ev)
    w = 1.0 / np.sqrt(p)
    fo = np.abs(S.foo - np.diag(np.diag(S.foo)))
    r1 = np.einsum("ik,kjab->ijab", fo, w, optimize=True) * w
    r2 = np.einsum("jk,ikab->ijab", fo, w, optimize=True) * w
    return float(1.0 - (r1 + r2).max())


def pcg(S, t0, nit, ref_e, lam_p=None):
    """PCG on F t = -g in the M metric with the diagonal preconditioner P, from t0.

    Returns a list of dict rows k=0..nit: J, err (J-E_ref), lower bounds, widths.  Row k costs k
    applications of F beyond the one that gives the initial residual."""
    p = pdiag(S.foo, S.ev)
    t = t0.copy()
    r = -(S.g + fop(t, S.foo, S.ev))  # -R
    rows = []
    z = r / p
    pdir = z.copy()
    rz = mdot(r, z)
    for k in range(nit + 1):
        j = mdot(S.g, t) - mdot(t, r)
        rr = mdot(r, r)
        row = dict(k=k, J=j, err=j - ref_e, L_dmin=j - rr / S.dmin, rr=rr, rz=rz)
        if lam_p:
            row["L_P"] = j - rz / lam_p
        rows.append(row)
        if k == nit or rz < 1e-28:
            break
        fp = fop(pdir, S.foo, S.ev)
        alpha = rz / mdot(pdir, fp)
        t = t + alpha * pdir
        r = r - alpha * fp
        z = r / p
        rz_new = mdot(r, z)
        pdir = z + (rz_new / rz) * pdir
        rz = rz_new
    return rows
