"""PNO-LMP2 and FNO in numpy (virtual-space truncations), for comparison with aux-space (PDEP) ones.

* boys_localize: Foster-Boys Jacobi sweeps on the occupied block (needs AoIntegrals.dipole).
* pno_bases: per-pair natural orbitals of the semicanonical MP2 pair density (DLPNO convention,
  T~ = 2T - T^T, occupation threshold t_cut), semicanonicalised inside each pair space.
* pno_lmp2: iterative LMP2 with amplitudes restricted to those pair spaces (Galerkin); reproduces
  canonical MP2 at t_cut = 0.  Also returns the semicanonical-amplitude (DLPNO-style) pair-energy
  correction for the discarded space.
* fno: global MP2 natural virtuals.
"""

import numpy as np


def boys_localize(Cocc, dip, sweeps=100, tol=1e-12):
    o = Cocc.shape[1]
    R = np.array([Cocc.T @ d @ Cocc for d in dip])  # (3, o, o)
    L = np.eye(o)
    for _ in range(sweeps):
        rot = 0.0
        for i in range(o):
            for j in range(i + 1, o):
                q = 0.5 * (R[:, i, i] - R[:, j, j])
                r = R[:, i, j]
                a = np.sum(q * q - r * r)
                b = 2 * np.sum(q * r)
                th = 0.25 * np.arctan2(b, a)
                if abs(th) < tol:
                    continue
                c, s = np.cos(th), np.sin(th)
                G = np.eye(o)
                G[i, i] = c
                G[j, j] = c
                G[i, j] = -s
                G[j, i] = s
                # columns i,j rotated: i' = c i + s j ; j' = -s i + c j
                R = np.einsum("xpq,pa,qb->xab", R, G, G, optimize=True)
                L = L @ G
                rot += abs(th)
        if rot < 1e-10:
            break
    return L


def local_blocks(L, Bov, Boo=None):
    Bl = np.einsum("Pia,ij->Pja", Bov, L, optimize=True)
    out = [Bl]
    if Boo is not None:
        out.append(np.einsum("Pik,ij,kl->Pjl", Boo, L, L, optimize=True))
    return out


def pair_integrals(Bov_loc):
    M, o, v = Bov_loc.shape
    I = (Bov_loc.reshape(M, o * v).T @ Bov_loc.reshape(M, o * v)).reshape(o, v, o, v)
    return I.transpose(0, 2, 1, 3)  # K[i,j,a,b] = (ia|jb)


def semicanonical_pair(Kij, Fii, Fjj, ev):
    D = Fii + Fjj - ev[:, None] - ev[None, :]
    return Kij / D, D


def pno_bases(K, Floc_diag, ev, tcut):
    """list of dicts per pair i<=j: X (v x n) semicanonical PNOs, eps (n,), plus semicanonical-
    amplitude energies (full / in PNO space)."""
    o = K.shape[0]
    pairs = {}
    for i in range(o):
        for j in range(i, o):
            T, D = semicanonical_pair(K[i, j], Floc_diag[i], Floc_diag[j], ev)
            Tt = 2 * T - T.T
            Dm = (Tt.T @ T + Tt @ T.T) / (1 + (i == j))
            w, U = np.linalg.eigh(Dm)
            keep = w >= tcut
            if tcut <= 0:
                keep[:] = True
            X = U[:, keep]
            # semicanonicalise
            Ft = X.T @ (ev[:, None] * X)
            e2, Q = np.linalg.eigh(Ft)
            X = X @ Q
            e0_full = np.sum(Tt * K[i, j])
            T0p = X @ (X.T @ T @ X) @ X.T
            e0_pno = np.sum((2 * T0p - T0p.T) * K[i, j])
            pairs[(i, j)] = dict(
                X=X, eps=e2, n=X.shape[1], e0_full=e0_full, e0_pno=e0_pno
            )
    return pairs


def pno_lmp2(K, Floc, ev, pairs, maxit=150, tol=1e-10):
    o, _, v, _ = K.shape
    Fd = np.diag(Floc)
    t = {}
    Tfull = np.zeros((o, o, v, v))
    for (i, j), p in pairs.items():
        X = p["X"]
        D = Fd[i] + Fd[j] - p["eps"][:, None] - p["eps"][None, :]
        t[(i, j)] = (X.T @ K[i, j] @ X) / D
        Tfull[i, j] = X @ t[(i, j)] @ X.T
        Tfull[j, i] = Tfull[i, j].T
    Foff = Floc - np.diag(Fd)
    e_old = 0.0
    for it in range(maxit):
        # full-space residual contributions from other pairs: -sum_k' F_ik T_kj - sum_k' F_kj T_ik
        A = np.einsum("ik,kjab->ijab", Foff, Tfull, optimize=True)
        Bq = np.einsum("kj,ikab->ijab", Foff, Tfull, optimize=True)
        newT = np.zeros_like(Tfull)
        for (i, j), p in pairs.items():
            X = p["X"]
            S = K[i, j] - A[i, j] - Bq[i, j]  # source in full virtual space
            tt = (X.T @ S @ X) / (Fd[i] + Fd[j] - p["eps"][:, None] - p["eps"][None, :])
            t[(i, j)] = tt
            newT[i, j] = X @ tt @ X.T
            newT[j, i] = newT[i, j].T
        Tfull = newT
        e = energy_full(Tfull, K)
        if abs(e - e_old) < tol and it > 2:
            break
        e_old = e
    return e, it + 1


def energy_full(T, K):
    return np.sum((2 * T - T.transpose(0, 1, 3, 2)) * K)


def pno_stats(pairs, o, v):
    ns = np.array([p["n"] for p in pairs.values()])
    mult = np.array([1 if i == j else 2 for (i, j) in pairs])
    return dict(
        n_mean=float(np.average(ns, weights=mult)),
        n_max=int(ns.max()),
        s2=float(np.sum(mult * ns.astype(float) ** 2)),  # sum over ordered pairs of n^2
        s4=float(np.sum(mult * ns.astype(float) ** 4)),
        full2=float(o * o * v * v),
        full4=float(o * o * v**4),
    )


def mp2_natural_virtuals(Bov, eo, ev):
    M, o, v = Bov.shape
    I = (
        (Bov.reshape(M, o * v).T @ Bov.reshape(M, o * v))
        .reshape(o, v, o, v)
        .transpose(0, 2, 1, 3)
    )
    D = (
        eo[:, None, None, None]
        + eo[None, :, None, None]
        - ev[None, None, :, None]
        - ev[None, None, None, :]
    )
    T = I / D
    Tt = 2 * T - T.transpose(0, 1, 3, 2)
    Dv = np.einsum("ijac,ijbc->ab", Tt, T, optimize=True)
    Dv = 0.5 * (Dv + Dv.T)
    w, U = np.linalg.eigh(Dv)
    o_ = np.argsort(w)[::-1]
    return w[o_], U[:, o_]


def fno_space(Bov, Bvv, eo, ev, U, nkeep):
    """truncate virtuals to the leading nkeep natural virtuals, semicanonicalised."""
    W = U[:, :nkeep]
    e2, Q = np.linalg.eigh(W.T @ (ev[:, None] * W))
    W = W @ Q
    return (
        np.tensordot(Bov, W, axes=([2], [0])),
        np.einsum("Pab,ai,bj->Pij", Bvv, W, W, optimize=True),
        e2,
        W,
    )
