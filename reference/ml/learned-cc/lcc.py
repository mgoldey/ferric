"""Weighted-diagram spin-orbital CCSD (numpy), the substrate of the learned-CC prototype.

CCSD is written in the T1-similarity-transformed picture: H~ = exp(-T1) H exp(T1) is an ordinary
(non-Hermitian) Hamiltonian, singles and doubles are the rank +1 / +2 projections of
H~ exp(T2), and the quadratic T2*T2 part of the doubles residual is split into diagram classes:

  Q[0] ladder        1/4  g[mn,ef] t_ij^ef t_mn^ab
  Q[1] occ-dress    -1/2 P(ij) t_im^ab (g[mn,ef] t_jn^ef)
  Q[2] vir-dress    -1/2 P(ab) t_ij^ae (g[mn,ef] t_mn^bf)
  Q[3] ring-direct  +1/2 P(ij)P(ab) t_im^ae d[mn,ef] t_jn^bf   (d = unantisymmetrised <mn|ef>)
  Q[4] ring-exch    -1/2 P(ij)P(ab) t_im^ae d[mn,fe] t_jn^bf

with g = d - d(e<->f).  All-ones weights give CCSD exactly.
"""

import numpy as np

CLASSES = ["ladder", "occ-dress", "vir-dress", "ring-direct", "ring-exch"]
NC = 5
es = np.einsum


def spin_orbital(h, eri, nocc_a, nocc_b=None):
    """Restricted MO integrals (h[p,q], chemist eri[p,q,r,s]) -> spin-orbital h_so and
    direct <pq|rs> d_so in the order [occ a, occ b, virt a, virt b]."""
    n = h.shape[0]
    nocc_b = nocc_a if nocc_b is None else nocc_b
    nv_a, nv_b = n - nocc_a, n - nocc_b
    spin = np.array([0] * nocc_a + [1] * nocc_b + [0] * nv_a + [1] * nv_b)
    orb = np.array(
        list(range(nocc_a))
        + list(range(nocc_b))
        + list(range(nocc_a, n))
        + list(range(nocc_b, n))
    )
    same = spin[:, None] == spin[None, :]
    hso = h[np.ix_(orb, orb)] * same
    e = eri[np.ix_(orb, orb, orb, orb)]
    sp = same[:, :, None, None] * same[None, None, :, :]
    chem = e * sp  # (pq|rs)
    d = chem.transpose(0, 2, 1, 3).copy()  # <pq|rs> = (pr|qs)
    return hso, d, nocc_a + nocc_b


def pij(x):  # antisymmetrise over i,j (axes 0,1)
    return x - x.transpose(1, 0, 2, 3)


def pab(x):
    return x - x.transpose(0, 1, 3, 2)


class Ham:
    def __init__(self, hso, d, no, e_nuc_core=0.0):
        self.h, self.d, self.no, self.n = hso, d, no, hso.shape[0]
        self.nv = self.n - no
        self.g = d - d.transpose(0, 1, 3, 2)
        o = slice(0, no)
        self.f = hso + es("pkqk->pq", self.g[:, o, :, o])
        self.eps = np.diag(self.f).copy()
        self.e0 = es("ii->", hso[o, o]) + 0.5 * es("ijij->", self.g[o, o, o, o])


def dress(H, t1):
    no, nv, n = H.no, H.nv, H.n
    if not np.any(t1):
        return H.h, H.d, H.g
    Tm = np.zeros((n, n))
    Tm[no:, :no] = t1.T  # Tm[a,i] = t_ia
    A = np.eye(n) - Tm
    B = np.eye(n) + Tm.T
    h = A @ H.h @ B.T
    d = es("Pp,Qq,Rr,Ss,pqrs->PQRS", A, A, B, B, H.d, optimize=True)
    return h, d, d - d.transpose(0, 1, 3, 2)


def quad_classes(g, d, t2, no):
    o = slice(0, no)
    v = slice(no, None)
    goovv = g[o, o, v, v]
    dn = d[o, o, v, v]  # d[m,n,e,f]
    dx = d[o, o, v, v].transpose(0, 1, 3, 2)  # d[m,n,f,e]
    Q = [None] * NC
    Q[0] = 0.25 * es("mnef,ijef,mnab->ijab", goovv, t2, t2, optimize=True)
    X = es("mnef,jnef->mj", goovv, t2, optimize=True)
    Q[1] = -0.5 * pij(es("imab,mj->ijab", t2, X, optimize=True))
    Y = es("mnef,mnbf->be", goovv, t2, optimize=True)
    Q[2] = -0.5 * pab(es("ijae,be->ijab", t2, Y, optimize=True))
    Q[3] = 0.5 * pab(pij(es("imae,mnef,jnbf->ijab", t2, dn, t2, optimize=True)))
    Q[4] = -0.5 * pab(pij(es("imae,mnef,jnbf->ijab", t2, dx, t2, optimize=True)))
    return Q


def residuals(H, t1, t2, w, extra=None, want_classes=False):
    """Return (e_corr, R1, R2).  w: length-5 class weights (ones = CCSD)."""
    no = H.no
    o, v = slice(0, no), slice(no, None)
    h, d, g = dress(H, t1)
    f = h + es("pkqk->pq", g[:, o, :, o])
    e0t = es("ii->", h[o, o]) + 0.5 * es("ijij->", g[o, o, o, o])
    ecorr = e0t - H.e0 + 0.25 * es("ijab,ijab->", g[o, o, v, v], t2)
    # singles
    R1 = (
        f[v, o].T
        + es("me,imae->ia", f[o, v], t2)
        + 0.5 * es("amef,imef->ia", g[v, o, v, v], t2)
        - 0.5 * es("nmei,mnae->ia", g[o, o, v, o], t2)
    )
    # doubles, linear part
    R2 = g[v, v, o, o].transpose(2, 3, 0, 1).copy()
    R2 += pab(es("ijae,be->ijab", t2, f[v, v]))
    R2 -= pij(es("imab,mj->ijab", t2, f[o, o]))
    R2 += 0.5 * es("abef,ijef->ijab", g[v, v, v, v], t2, optimize=True)
    R2 += 0.5 * es("mnij,mnab->ijab", g[o, o, o, o], t2, optimize=True)
    R2 += pab(pij(es("imae,mbej->ijab", t2, g[o, v, v, o], optimize=True)))
    Q = quad_classes(g, d, t2, no)
    for k in range(NC):
        R2 += w[k] * Q[k]
    if extra is not None:
        R2 += extra(Q, t2)  # nosec B610 (callable, not Django)
    if want_classes:
        return ecorr, R1, R2, Q
    return ecorr, R1, R2


class Diis:
    def __init__(self, n=8):
        self.v, self.e, self.n = [], [], n

    def push(self, x, e):
        self.v.append(x.copy())
        self.e.append(e.copy())
        if len(self.v) > self.n:
            self.v.pop(0)
            self.e.pop(0)
        m = len(self.v)
        if m < 2:
            return x
        B = -np.ones((m + 1, m + 1))
        B[m, m] = 0
        for i in range(m):
            for j in range(m):
                B[i, j] = self.e[i] @ self.e[j]
        sc = np.abs(np.diag(B)[:m]).max()
        B[:m, :m] /= sc
        rhs = np.zeros(m + 1)
        rhs[m] = -1
        try:
            c = np.linalg.solve(B, rhs)[:m]
        except np.linalg.LinAlgError:
            return x
        return sum(ci * vi for ci, vi in zip(c, self.v))


def solve(H, w=None, extra=None, t0=None, tol=1e-9, maxit=200, damp=0.0, verbose=False):
    """Solve the weighted-CCSD equations.  Returns dict(e, t1, t2, converged, iters, res)."""
    w = np.ones(NC) if w is None else np.asarray(w, float)
    no, nv = H.no, H.nv
    eo, ev = H.eps[:no], H.eps[no:]
    D1 = eo[:, None] - ev[None, :]
    D2 = (
        eo[:, None, None, None]
        + eo[None, :, None, None]
        - ev[None, None, :, None]
        - ev[None, None, None, :]
    )
    if t0 is None:
        t1 = np.zeros((no, nv))
        t2 = np.zeros((no, no, nv, nv))
        # MP2 start
        _, _, R2 = residuals(H, t1, t2, w, None)
        t2 = R2 / D2
    else:
        t1, t2 = t0[0].copy(), t0[1].copy()
    diis = Diis()
    eold = 0.0
    conv, res = False, np.inf
    for it in range(1, maxit + 1):
        e, R1, R2 = residuals(H, t1, t2, w, extra)
        res = max(np.abs(R1).max(), np.abs(R2).max())
        if not np.isfinite(res) or res > 1e6:
            break
        if res < tol and abs(e - eold) < 1e-11:
            conv = True
            break
        eold = e
        n1, n2 = t1 + R1 / D1, t2 + R2 / D2
        x = np.concatenate([n1.ravel(), n2.ravel()])
        err = np.concatenate([(n1 - t1).ravel(), (n2 - t2).ravel()])
        x = diis.push(x, err)
        t1 = x[: no * nv].reshape(no, nv)
        t2 = x[no * nv :].reshape(no, no, nv, nv)
        if verbose:
            print(it, e, res)
    return dict(e=e, t1=t1, t2=t2, converged=conv, iters=it, res=res)


# Named members of the family -------------------------------------------------------------
W_CCSD = np.ones(NC)
# DCSD (Kats-Manby): no quadratic ladder, dress terms halved, direct ring only
W_DCSD = np.array([0.0, 0.5, 0.5, 1.0, 0.0])


def e_triples(H, t1, t2):
    """Spin-orbital (T) correction on a canonical reference from the BARE Hamiltonian."""
    no = H.no
    o, v = slice(0, no), slice(no, None)
    g = H.g
    eo, ev = H.eps[:no], H.eps[no:]
    D = (
        eo[:, None, None, None, None, None]
        + eo[None, :, None, None, None, None]
        + eo[None, None, :, None, None, None]
        - ev[None, None, None, :, None, None]
        - ev[None, None, None, None, :, None]
        - ev[None, None, None, None, None, :]
    )

    def p_i_jk(x):
        return x - x.transpose(1, 0, 2, 3, 4, 5) - x.transpose(2, 1, 0, 3, 4, 5)

    def p_a_bc(x):
        return x - x.transpose(0, 1, 2, 4, 3, 5) - x.transpose(0, 1, 2, 5, 4, 3)

    W = es("jkae,bcei->ijkabc", t2, g[v, v, v, o], optimize=True)
    W2 = es("ilbc,lajk->ijkabc", t2, g[o, v, o, o], optimize=True)
    Wc = p_a_bc(p_i_jk(W - W2))
    Vd = es("ia,jkbc->ijkabc", t1, g[o, o, v, v], optimize=True)
    Vd = p_a_bc(p_i_jk(Vd))
    return (1.0 / 36.0) * np.sum(Wc * (Wc + Vd) / D)
