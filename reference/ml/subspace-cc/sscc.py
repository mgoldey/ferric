"""Subspace-projected CCSD (eigenvector-continuation style) on top of the learned-cc numpy CCSD.

Pieces
  Problem      geometry -> integrals in canonical RHF orbitals (+ AO coefficients, overlap)
  res_ad       CCSD residual written for ad.py (reverse mode), == lcc.residuals(w=1)
  lagrangian   gradient of E + <Lambda|R> wrt (t1,t2): J^T Lambda + dE/dT
  solve_lambda Lambda equations (Jacobi/DIIS on the AD gradient)
  transport    rotate snapshot amplitudes into the new orbital frame (per-block Procrustes)
  galerkin     K x K Newton on <Lambda_j|R(sum c_k T_k)> = 0
"""

import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "learned-cc"))
import ad
import lcc
from lcc import Ham, spin_orbital, residuals, Diis
from ferric import BasisSet, AoIntegrals, run_rhf

W1 = np.ones(5)


# ---------------------------------------------------------------- problem setup
class Problem:
    """6-31G (or other bundled) frozen-core canonical RHF problem at one geometry."""

    def __init__(self, mol, bs_name="6-31g", nfc=1):
        bs = BasisSet.bundled(bs_name)
        rh = run_rhf(mol, bs)
        C = np.asarray(rh.mo_coefficients())
        ints = AoIntegrals(mol, bs)
        nocc = ints.nelec // 2
        hc = ints.hcore()
        Cc = C[:, :nfc]
        J, K = ints.jk(Cc @ Cc.T)
        heff = hc + 2 * J - K
        Ca = C[:, nfc:]
        self.mol, self.bs = mol, bs
        self.C, self.S = Ca, np.asarray(ints.overlap())
        self.h = Ca.T @ heff @ Ca
        self.eri = ints.ao2mo(Ca, Ca, Ca, Ca)
        self.nocc, self.nact = nocc - nfc, Ca.shape[1]
        self.ehf = rh.total_energy
        self.eps = np.asarray(rh.orbital_energies())[nfc:]
        hso, d, no = spin_orbital(self.h, self.eri, self.nocc)
        self.H = Ham(hso, d, no)
        self.no, self.nv = no, self.H.nv


# ---------------------------------------------------------------- AD residual
def res_ad(H, t1, t2, hdelta=None):
    """CCSD (all weights 1) energy and residuals as ad.V nodes; matches lcc.residuals."""
    no, nv, n = H.no, H.nv, H.n
    o, v = slice(0, no), slice(no, None)
    Io, Iv = np.eye(n)[:, :no], np.eye(n)[:, no:]
    Ioo = np.eye(no)
    Tm = ad.einsum("Pa,ia,Qi->PQ", Iv, t1, Io)  # Tm[a,i] = t_ia
    A = np.eye(n) - Tm
    B = np.eye(n) + Tm.T
    hb = H.h if hdelta is None else H.h + hdelta
    h = ad.einsum("PQ,QR,SR->PS", A, hb, B)
    d = ad.einsum("Pp,Qq,Rr,Ss,pqrs->PQRS", A, A, B, B, H.d)
    g = d - ad.transpose(d, (0, 1, 3, 2))
    f = h + ad.einsum("pkqm,km->pq", g[:, o, :, o], Ioo)
    e0 = ad.einsum("ij,ij->", h[o, o], Ioo) + 0.5 * ad.einsum(
        "ijkl,ik,jl->", g[o, o, o, o], Ioo, Ioo
    )
    ecorr = e0 - H.e0 + 0.25 * ad.einsum("ijab,ijab->", g[o, o, v, v], t2)

    def pij(x):
        return x - ad.transpose(x, (1, 0, 2, 3))

    def pab(x):
        return x - ad.transpose(x, (0, 1, 3, 2))

    R1 = (
        ad.transpose(f[v, o], (1, 0))
        + ad.einsum("me,imae->ia", f[o, v], t2)
        + 0.5 * ad.einsum("amef,imef->ia", g[v, o, v, v], t2)
        - 0.5 * ad.einsum("nmei,mnae->ia", g[o, o, v, o], t2)
    )
    R2 = ad.transpose(g[v, v, o, o], (2, 3, 0, 1))
    R2 = R2 + pab(ad.einsum("ijae,be->ijab", t2, f[v, v]))
    R2 = R2 - pij(ad.einsum("imab,mj->ijab", t2, f[o, o]))
    R2 = R2 + 0.5 * ad.einsum("abef,ijef->ijab", g[v, v, v, v], t2)
    R2 = R2 + 0.5 * ad.einsum("mnij,mnab->ijab", g[o, o, o, o], t2)
    R2 = R2 + pab(pij(ad.einsum("imae,mbej->ijab", t2, g[o, v, v, o])))
    goovv, dn = g[o, o, v, v], d[o, o, v, v]
    dx = ad.transpose(dn, (0, 1, 3, 2))
    R2 = R2 + 0.25 * ad.einsum("mnef,ijef,mnab->ijab", goovv, t2, t2)
    X = ad.einsum("mnef,jnef->mj", goovv, t2)
    R2 = R2 - 0.5 * pij(ad.einsum("imab,mj->ijab", t2, X))
    Y = ad.einsum("mnef,mnbf->be", goovv, t2)
    R2 = R2 - 0.5 * pab(ad.einsum("ijae,be->ijab", t2, Y))
    R2 = R2 + 0.5 * pab(pij(ad.einsum("imae,mnef,jnbf->ijab", t2, dn, t2)))
    R2 = R2 - 0.5 * pab(pij(ad.einsum("imae,mnef,jnbf->ijab", t2, dx, t2)))
    return ecorr, R1, R2


def pair(L1, L2, R1, R2):
    """<Lambda|R> over unique amplitudes (singles 1, doubles 1/4 on full antisymmetric tensors)."""
    return np.sum(L1 * R1) + 0.25 * np.sum(L2 * R2)


def antisym(x):
    """Project a (ijab) tensor on the antisymmetric subspace in both pairs."""
    x = x - x.transpose(1, 0, 2, 3)
    x = x - x.transpose(0, 1, 3, 2)
    return 0.25 * x


def lagr_grad(H, t1, t2, L1, L2, hdelta=None):
    """(value, g1, g2): L = E + <Lambda|R>, gradient wrt unique-scaled (t1, t2): g1 = dL/dt1,
    g2 = 4 P dL/dt2 (so that g ~ -D*Lambda for diagonal D). Also returns E and <Lambda|R>."""
    T1, T2 = ad.V(t1), ad.V(t2)
    E, R1, R2 = res_ad(H, T1, T2, hdelta)
    # scalar L = E + sum(L1*R1) + 1/4 sum(L2*R2): seed gradients through a linear combination
    Lv = E.val + pair(L1, L2, R1.val, R2.val)
    seeds = {}
    # build scalar node
    s1 = ad.einsum("ia,ia->", R1, L1)
    s2 = ad.einsum("ijab,ijab->", R2, L2 * 0.25)
    out = E + s1 + s2
    g1, g2 = ad.grad(out, np.array(1.0), [T1, T2])
    return Lv, g1, 4.0 * antisym(g2), float(E.val), float(pair(L1, L2, R1.val, R2.val))


def denoms(H):
    no = H.no
    eo, ev = H.eps[:no], H.eps[no:]
    D1 = eo[:, None] - ev[None, :]
    D2 = (
        eo[:, None, None, None]
        + eo[None, :, None, None]
        - ev[None, None, :, None]
        - ev[None, None, None, :]
    )
    return D1, D2


def solve_ccsd(H, t0=None, tol=1e-9, maxit=100):
    r = lcc.solve(H, W1, None, t0=t0, tol=tol, maxit=maxit)
    return r


def solve_lambda(H, t1, t2, tol=1e-9, maxit=100, l0=None):
    """Lambda equations dL/dT = 0 at the converged T (Jacobi + DIIS on the AD gradient)."""
    D1, D2 = denoms(H)
    L1, L2 = (t1.copy(), t2.copy()) if l0 is None else (l0[0].copy(), l0[1].copy())
    diis = Diis()
    for it in range(1, maxit + 1):
        _, g1, g2, _, _ = lagr_grad(H, t1, t2, L1, L2)
        res = max(np.abs(g1).max(), np.abs(g2).max())
        if res < tol:
            return L1, L2, it, res
        # g ~ c - D Lambda  ->  Lambda += g / D
        n1, n2 = L1 + g1 / D1, L2 + g2 / D2
        x = diis.push(
            np.concatenate([n1.ravel(), n2.ravel()]),
            np.concatenate([(n1 - L1).ravel(), (n2 - L2).ravel()]),
        )
        L1 = x[: L1.size].reshape(L1.shape)
        L2 = x[L1.size :].reshape(L2.shape)
    return L1, L2, maxit, res


# ---------------------------------------------------------------- orbital transport
def _polar(M):
    U, _, Vt = np.linalg.svd(M)
    return Vt.T @ U.T  # W maximising tr(M W)


def procrustes_rotations(snap, new):
    """Orthogonal W_o, W_v (spatial, acting inside the new problem's occ / vir canonical blocks)
    so that new_orbital @ W best resembles the snapshot's: block-wise polar decomposition of
    C_snap^T S_new C_new.  snap/new are Problems (snap needs C; the new overlap is used)."""
    M = snap.C.T @ new.S @ new.C
    no = new.nocc
    Wo = _polar(M[:no, :no])
    Wv = _polar(M[no:, no:])
    return Wo, Wv


def localized_rotations(snap, new):
    """Localized-orbital alignment: Boys-localize the active occupied orbitals at both geometries,
    pair each new localized orbital with the snapshot's by largest overlap (Hungarian, with sign),
    and express that pairing as an occupied rotation of the new canonical frame; virtuals use the
    block Procrustes (they are not localized)."""
    from scipy.optimize import linear_sum_assignment
    import ferric

    def loc(P):
        r = ferric.boys_localize(P.mol, P.bs, P.C[:, : P.nocc])
        Cl = np.asarray(r.c_loc())
        U = P.C[:, : P.nocc].T @ P.S @ Cl  # canonical-occ -> localized rotation
        return Cl, U

    Cs, Us = loc(snap)
    Cn, Un = loc(new)
    M = Cs.T @ new.S @ Cn  # snapshot-localized x new-localized
    ri, ci = linear_sum_assignment(-np.abs(M))
    Pm = np.zeros(
        (new.nocc, new.nocc)
    )  # Pm[j, i]: new localized j <- snapshot localized i
    for i, j in zip(ri, ci):
        Pm[j, i] = np.sign(M[i, j])
    Wo = Un @ Pm @ Us.T
    _, Wv = procrustes_rotations(snap, new)
    return Wo, Wv


def _so_block(W):
    z = np.zeros_like(W)
    return np.block([[W, z], [z, W]])


def transport(snap_amps, Wo, Wv):
    """Express amplitudes given in the snapshot frame in the new problem's canonical frame:
    t1^new = Wo t1 Wv^T,  t2^new = Wo Wo t2 Wv Wv (spin-orbital, alpha/beta blocks)."""
    t1, t2 = snap_amps
    Uo, Uv = _so_block(Wo), _so_block(Wv)
    t1n = np.einsum("ij,ab,jb->ia", Uo, Uv, t1, optimize=True)
    t2n = np.einsum("ik,jl,ac,bd,klcd->ijab", Uo, Uo, Uv, Uv, t2, optimize=True)
    return t1n, t2n


def identity_rot(p):
    return np.eye(p.nocc), np.eye(p.nact - p.nocc)


# ---------------------------------------------------------------- Galerkin solve
class Counter:
    def __init__(self):
        self.builds = 0  # residual evaluations (one E + R1 + R2 build)
        self.back = 0  # reverse sweeps


def combine(c, Ts):
    return (
        sum(ck * T[0] for ck, T in zip(c, Ts)),
        sum(ck * T[1] for ck, T in zip(c, Ts)),
    )


def galerkin(
    H,
    Ts,
    Ls,
    c0,
    tol=1e-9,
    maxit=20,
    fd=1e-5,
    cnt=None,
    mode="lambda",
    jac0=None,
    broyden=False,
):
    """Newton on F_j(c) = <P_j|R(sum_k c_k T_k)> = 0.  mode 'lambda' -> P_j = Lambda_j (the
    brief), 'amp' -> P_j = T_j (plain Galerkin, an ablation).  Jacobian by forward differences
    along the K snapshot directions (K extra residual builds per Newton step), or Broyden updates
    from jac0 (0 extra builds after the first residual).  Returns dict."""
    cnt = cnt or Counter()
    P = Ls if mode == "lambda" else Ts
    K = len(Ts)

    def Fv(c):
        t1, t2 = combine(c, Ts)
        e, R1, R2 = residuals(H, t1, t2, W1)
        cnt.builds += 1
        return np.array([pair(p[0], p[1], R1, R2) for p in P]), e, (R1, R2)

    c = np.asarray(c0, float).copy()
    F, e, R = Fv(c)
    J = None if jac0 is None else jac0.copy()
    hist = [np.abs(F).max()]
    Jlast = J
    trace = [(cnt.builds, e)]  # (cumulative builds, energy at the accepted point)
    for it in range(maxit):
        if np.abs(F).max() < tol:
            break
        if J is None:
            J = np.empty((K, K))
            for k in range(K):
                ck = c.copy()
                ck[k] += fd
                Fk, _, _ = Fv(ck)
                J[:, k] = (Fk - F) / fd
            Jlast = J.copy()
        dc = np.linalg.lstsq(J, -F, rcond=1e-12)[0]
        # damped step (guard against wild Newton steps far from the solution)
        step = 1.0
        for _ in range(8):
            Fn, en, Rn = Fv(c + step * dc)
            if np.abs(Fn).max() < np.abs(F).max() or step < 0.1:
                break
            step *= 0.5
        if broyden:
            s = step * dc
            y = Fn - F
            J = J + np.outer(y - J @ s, s) / (s @ s)
            Jlast = J.copy()
        else:
            J = None
        c = c + step * dc
        F, e, R = Fn, en, Rn
        hist.append(np.abs(F).max())
        trace.append((cnt.builds, e))
    t1, t2 = combine(c, Ts)
    return dict(
        c=c,
        e=e,
        t=(t1, t2),
        F=F,
        J=J,
        trace=trace,
        Jlast=Jlast,
        hist=hist,
        R=R,
        iters=it,
        builds=cnt.builds,
    )


def cardinal(x, xs):
    """Interpolation weights c0(x) with c0(x_k) = e_k: Lagrange polynomial in 1D, cubic-RBF with
    linear polynomial augmentation otherwise (exact for constants/linears).  Sums to 1."""
    x, xs = np.atleast_1d(x), np.atleast_2d(xs)
    K, dim = xs.shape
    if dim == 1:
        w = np.ones(K)
        for k in range(K):
            for m in range(K):
                if m != k:
                    w[k] *= (x[0] - xs[m, 0]) / (xs[k, 0] - xs[m, 0])
        return w
    sc = xs.max(0) - xs.min(0)
    X, x_ = xs / sc, x / sc
    d = np.linalg.norm(X[:, None] - X[None], axis=2)
    A = np.zeros((K + dim + 1, K + dim + 1))
    A[:K, :K] = d**3
    A[:K, K] = 1
    A[:K, K + 1 :] = X
    A[K, :K] = 1
    A[K + 1 :, :K] = X.T
    b = np.concatenate([np.linalg.norm(X - x_, axis=1) ** 3, [1], x_])
    return np.linalg.lstsq(A, b, rcond=None)[0][:K]
