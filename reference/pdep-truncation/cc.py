"""Spin-orbital CCD (T1 = 0) over (possibly aux-projected) density-fitted integrals, numpy.

Equations: Crawford's spin-orbital CCSD with t1 = 0 (Stanton-Gauss intermediates), canonical RHF
orbitals, DIIS.  Takes spatial B blocks in any aux basis; spin orbitals are interleaved (2p+sigma).
"""

import numpy as np


def so_block(B):
    M, p, q = B.shape
    X = np.zeros((M, p, 2, q, 2))
    X[:, :, 0, :, 0] = B
    X[:, :, 1, :, 1] = B
    return X.reshape(M, 2 * p, 2 * q)


class CCD:
    def __init__(self, Boo, Bov, Bvv, eo, ev, foo=None, pno=None):
        """foo: optional occupied Fock block (spatial, o x o) for a non-canonical (local) occupied
        basis; eo is then ignored for the denominators (its diagonal is used).
        pno: optional dict {(i<=j): (X, eps)} pair virtual spaces (semicanonical) -> Galerkin PNO-CCD."""
        if foo is None:
            foo = np.diag(eo)
        self.foo_off = np.kron(foo - np.diag(np.diag(foo)), np.eye(2))
        eo = np.diag(foo)
        self.pno = pno
        self.eo = np.repeat(eo, 2)
        self.ev = np.repeat(ev, 2)
        o, v = 2 * len(eo), 2 * len(ev)
        Soo, Sov, Svv = so_block(Boo), so_block(Bov), so_block(Bvv)
        # <ij||ab>
        J = np.tensordot(Sov, Sov, axes=([0], [0]))  # (i a j b)
        self.oovv = J.transpose(0, 2, 1, 3) - J.transpose(0, 2, 3, 1)
        Jo = np.tensordot(Soo, Soo, axes=([0], [0]))  # (m i n j)
        self.oooo = Jo.transpose(0, 2, 1, 3) - Jo.transpose(0, 2, 3, 1)  # <mn||ij>
        Jv = np.tensordot(Svv, Svv, axes=([0], [0]))  # (a e b f)
        self.vvvv = Jv.transpose(0, 2, 1, 3) - Jv.transpose(0, 2, 3, 1)  # <ab||ef>
        # <mb||ej> = (me|bj) - (mj|be)
        Sbj = Sov.transpose(0, 2, 1)  # (b? ) vo block: (P, v, o) = (P,b,j)
        A = np.tensordot(Sov, Sbj, axes=([0], [0]))  # (m e b j)
        Bm = np.tensordot(Soo, Svv, axes=([0], [0]))  # (m j b e)
        self.ovvo = A.transpose(0, 2, 1, 3) - Bm.transpose(0, 2, 3, 1)  # [m,b,e,j]
        self.o, self.v = o, v
        self.D = (
            self.eo[:, None, None, None]
            + self.eo[None, :, None, None]
            - self.ev[None, None, :, None]
            - self.ev[None, None, None, :]
        )

    def energy(self, t):
        return 0.25 * np.sum(self.oovv * t)

    def residual_t(self, t):
        oovv, oooo, vvvv, ovvo = self.oovv, self.oooo, self.vvvv, self.ovvo
        Fae = -0.5 * np.einsum("mnef,mnaf->ae", oovv, t, optimize=True)
        Fmi = 0.5 * np.einsum("mnef,inef->mi", oovv, t, optimize=True) + self.foo_off
        Wmnij = oooo + 0.25 * np.einsum("mnef,ijef->mnij", oovv, t, optimize=True)
        o, v = self.o, self.v
        Wabef = vvvv + 0.25 * np.einsum("mnef,mnab->abef", oovv, t, optimize=True)
        Wmbej = ovvo - 0.5 * np.einsum("mnef,jnfb->mbej", oovv, t, optimize=True)
        X = oovv.copy()
        T1 = np.einsum("ijae,be->ijab", t, Fae, optimize=True)
        X += T1 - T1.transpose(0, 1, 3, 2)
        T2 = np.einsum("imab,mj->ijab", t, Fmi, optimize=True)
        X -= T2 - T2.transpose(1, 0, 2, 3)
        X += 0.5 * np.einsum("mnab,mnij->ijab", t, Wmnij, optimize=True)
        X += 0.5 * (t.reshape(o * o, v * v) @ Wabef.reshape(v * v, v * v).T).reshape(
            o, o, v, v
        )
        T3 = np.einsum("imae,mbej->ijab", t, Wmbej, optimize=True)
        X += (
            T3
            - T3.transpose(1, 0, 2, 3)
            - T3.transpose(0, 1, 3, 2)
            + T3.transpose(1, 0, 3, 2)
        )
        return X

    def divide(self, X):
        if self.pno is None:
            return X / self.D
        o2, v2 = self.o // 2, self.v // 2
        X8 = X.reshape(o2, 2, o2, 2, v2, 2, v2, 2)
        T8 = np.zeros_like(X8)
        fo = self.eo[::2]
        for i in range(o2):
            for j in range(o2):
                Xp, eps = self.pno[(min(i, j), max(i, j))]
                S = np.einsum(
                    "aA,bB,xyAsBt->xyasbt", Xp.T, Xp.T, X8[i, :, j], optimize=True
                )
                # S axes: x y p s q t ; den over (p, q)
                den = fo[i] + fo[j] - eps[:, None] - eps[None, :]
                S = S / den[None, None, :, None, :, None]
                T8[i, :, j] = np.einsum(
                    "aA,bB,xyAsBt->xyasbt", Xp, Xp, S, optimize=True
                )
        return T8.reshape(X.shape)

    def solve(self, tol=1e-10, maxit=100, diis=8, verbose=False):
        t = self.divide(self.oovv)
        e_old = self.energy(t)
        hist = []
        for it in range(maxit):
            tn = self.divide(self.residual_t(t))
            err = tn - t
            hist.append((tn.copy(), err.copy()))
            hist = hist[-diis:]
            if len(hist) > 2:
                n = len(hist)
                Bm = -np.ones((n + 1, n + 1))
                Bm[n, n] = 0
                for a in range(n):
                    for b in range(n):
                        Bm[a, b] = np.sum(hist[a][1] * hist[b][1])
                rhs = np.zeros(n + 1)
                rhs[n] = -1
                try:
                    c = np.linalg.solve(Bm, rhs)[:n]
                    tn = sum(ci * h[0] for ci, h in zip(c, hist))
                except np.linalg.LinAlgError:
                    pass
            t = tn
            e = self.energy(t)
            if verbose:
                print(it, e, abs(e - e_old))
            if abs(e - e_old) < tol and np.abs(err).max() < 1e-7:
                self.iterations = it + 1
                self.t = t
                return e
            e_old = e
        raise RuntimeError("CCD not converged")


def ccd_corr(Boo, Bov, Bvv, eo, ev, **kw):
    return CCD(Boo, Bov, Bvv, eo, ev).solve(**kw)
