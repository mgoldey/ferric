"""ISDF / THC for long-range (erf) exchange.

Pair densities rho_mn(r) = phi_m(r) phi_n(r) are interpolated on k points:
    rho_mn ~ sum_k phi_m(r_k) phi_n(r_k) zeta_k,   X[(mn),k] = phi_m(r_k) phi_n(r_k).
With zeta free functions, the least-squares zeta = X^+ rho does not depend on
the metric, so the ISDF ERI is the pair-space projection P (mn|ls) P with
P = X G^+ X^T, G = X^T X = (Phi^T Phi)o(Phi^T Phi). Hence
    V = G^+ H G^+,  H_kl = (rho_k | erf | rho_l),  rho_k = sum_mn phi_m(k) phi_n(k) phi_m phi_n,
    K_mn = sum_kl Phi_mk [V o (Phi^T D Phi)]_kl Phi_nl.
Here H is taken from the erf-fitted DF tensor B (def2-universal-jkfit),
H = W^T W, W_P,k = sum_mn B_P,mn phi_m(k) phi_n(k): the ISDF error is then
measured against DF with the same B (DF itself is 1e-3 uEh from exact).
"""

from __future__ import annotations

import math

import numpy as np

import ferric


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def candidates(mol, nrad=24, nang=(14, 26, 50), rmax=9.0, seed=0):
    """Atom-centred candidate points (Bohr): log-spaced radii, Fibonacci shells.
    Returns points, owning atom, crude weights (r^2 dr 4pi/n, Voronoi-pruned)."""
    xyz = np.array(mol.coords_bohr())
    rng = np.random.default_rng(seed)
    pts, own, w = [], [], []
    rs = np.geomspace(0.03, rmax, nrad)
    dr = np.gradient(rs)
    for a, c in enumerate(xyz):
        for r, d in zip(rs, dr):
            n = nang[0] if r < 0.3 else nang[1] if r < 1.2 else nang[2]
            # random rotation per shell
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            p = c + r * fib_sphere(n) @ q
            pts.append(p)
            own += [a] * n
            w += [4 * math.pi * r * r * d / n] * n
    pts = np.concatenate(pts)
    own = np.array(own)
    w = np.array(w)
    # Voronoi prune: keep a point only if its own atom is the nearest
    dist = np.linalg.norm(pts[:, None, :] - xyz[None], axis=2)
    keep = dist.argmin(1) == own
    return pts[keep], own[keep], w[keep]


def ao_values(mol, bs, pts):
    return np.ascontiguousarray(ferric.eval_ao_on_points(mol, bs, pts).T)  # (nao, npts)


def w_matrix(B, Phi, chunk=256):
    """W[P,c] = sum_mn B[P,m,n] Phi[m,c] Phi[n,c]; B (naux,nao,nao)."""
    naux, nao, _ = B.shape
    W = np.empty((naux, Phi.shape[1]))
    B2 = B.reshape(naux * nao, nao)
    for c0 in range(0, Phi.shape[1], chunk):
        P = Phi[:, c0 : c0 + chunk]
        T = (B2 @ P).reshape(naux, nao, -1)
        W[:, c0 : c0 + chunk] = np.einsum("pmc,mc->pc", T, P, optimize=True)
    return W


def select_erf_greedy(Phi, W, kmax, rel_tol=1e-10):
    """Greedy column selection: add the candidate whose orthogonalized pair vector
    captures most of the erf-fitted tensor (||B x'||^2 / ||x'||^2)."""
    nc = Phi.shape[1]
    gdiag = (Phi * Phi).sum(0) ** 2
    d = gdiag.copy()
    L = np.zeros((nc, kmax))
    Wr = W.copy()
    wn = (Wr * Wr).sum(0)
    piv = []
    gains = []
    for j in range(kmax):
        ok = d > rel_tol * gdiag
        score = np.where(ok, wn / np.maximum(d, 1e-300), -1.0)
        c = int(score.argmax())
        if score[c] <= 0:
            break
        piv.append(c)
        gains.append(score[c])
        gcol = (Phi.T @ Phi[:, c]) ** 2
        l = (gcol - L[:, :j] @ L[c, :j]) / math.sqrt(d[c])
        L[:, j] = l
        d = d - l * l
        bu = Wr[:, c] / math.sqrt(d[c] + l[c] * l[c])  # B u_j
        Wr -= np.outer(bu, l)
        wn = (Wr * Wr).sum(0)
    return np.array(piv), np.array(gains)


def select_l2_cholesky(Phi, kmax, weights=None, rel_tol=1e-12):
    """Standard ISDF: pivoted Cholesky of G = (Phi^T Phi)^2 (optionally sqrt-weighted)."""
    P = Phi if weights is None else Phi * np.sqrt(np.sqrt(weights))[None]  # w^(1/4) per Phi -> w^(1/2) per pair
    nc = P.shape[1]
    d = (P * P).sum(0) ** 2
    d0 = d.copy()
    L = np.zeros((nc, kmax))
    piv = []
    for j in range(kmax):
        c = int(d.argmax())
        if d[c] <= rel_tol * d0.max():
            break
        piv.append(c)
        gcol = (P.T @ P[:, c]) ** 2
        l = (gcol - L[:, :j] @ L[c, :j]) / math.sqrt(d[c])
        L[:, j] = l
        d = d - l * l
    return np.array(piv)


def isdf_V(Phi_k, W_k, rcond=1e-12):
    G = (Phi_k.T @ Phi_k) ** 2
    e, U = np.linalg.eigh(G)
    keep = e > rcond * e.max()
    Gi = (U[:, keep] / e[keep]) @ U[:, keep].T
    C = W_k @ Gi  # (naux, k): c_P
    return C.T @ C


def isdf_K(Phi_k, V, D):
    M = Phi_k.T @ D @ Phi_k
    return Phi_k @ (V * M) @ Phi_k.T


def df_K(B, D):
    naux, nao, _ = B.shape
    T = (B.reshape(naux * nao, nao) @ D).reshape(naux, nao, nao)
    return np.einsum("pmk,pnk->mn", T, B, optimize=True)


def density(n, mol, bs):
    """Converged wB97X/def2-SVP density: pao_df's cache, else our own (.cache/)."""
    from pathlib import Path
    for f in (Path('/home/user/ferric/prototypes/pao_df/.lr_aux_cache') / f'D_C{n}.npy',
              Path(__file__).with_name('.cache') / f'D_C{n}.npy'):
        if f.exists():
            return np.load(f)
    r = ferric.run_dft(mol, bs, 'HYB_GGA_XC_WB97X', rsh_sr_exchange='link', screening='csb')
    d = np.asarray(r.density())
    np.save(f, d)
    return d
