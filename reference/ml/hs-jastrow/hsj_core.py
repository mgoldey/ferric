"""Determinant-space (FCI-basis) machinery for the brute-force Jastrow-Slater expressivity gate.

State layout: C[ia, ib], strings are bitmasks in ascending order (bit p = orbital p occupied),
the same layout as ferric's CasCiResult.ci_vector.

Ansatz (spatial orbitals, all orbitals orthonormal, J lives in a FIXED local basis chi):
    psi = U_K  D(J)  Phi(C)          (U_K = exp(K) orbital rotation, optional)
    D(J)  = exp(-1/2 sum_c  x_c^T J_c x_c)   diagonal in the determinant basis,
            x_c = n_alpha + n_beta (charge channel 'N') or n_alpha - n_beta (spin channel 'm')
    Phi(C) = det(C_alpha) det(C_beta), C free (n x nocc); closed-shell restricted => C_alpha=C_beta
Energy is the Rayleigh quotient, hence a strict variational upper bound on E_FCI.
"""

import itertools
import numpy as np
from scipy.linalg import expm


def strings(n, k):
    out = []
    for c in itertools.combinations(range(n), k):
        out.append(sum(1 << p for p in c))
    out.sort()
    return np.array(out, dtype=np.int64)


def occ_matrix(strs, n):
    return np.array([[(s >> p) & 1 for p in range(n)] for s in strs], dtype=float)


class FCISpace:
    def __init__(self, n, na, nb):
        self.n, self.na, self.nb = n, na, nb
        self.sa = strings(n, na)
        self.sb = strings(n, nb)
        self.A = occ_matrix(self.sa, n)  # (nsa, n)
        self.B = occ_matrix(self.sb, n)
        self.ta = self._tables(self.sa)
        self.tb = self._tables(self.sb) if nb != na else self.ta
        self.lista = [[p for p in range(n) if (s >> p) & 1] for s in self.sa]
        self.listb = [[p for p in range(n) if (s >> p) & 1] for s in self.sb]
        self.ndet = len(self.sa) * len(self.sb)

    def _tables(self, strs):
        n = self.n
        idx = {int(s): i for i, s in enumerate(strs)}
        tab = {}
        for p in range(n):
            for q in range(n):
                src, tgt, sgn = [], [], []
                for i, s in enumerate(strs):
                    s = int(s)
                    if not (s >> q) & 1:
                        continue
                    if p == q:
                        src.append(i)
                        tgt.append(i)
                        sgn.append(1.0)
                        continue
                    if (s >> p) & 1:
                        continue
                    s1 = s ^ (1 << q)
                    # sign of a+_p a_q: parity of electrons strictly between p and q
                    lo, hi = min(p, q), max(p, q)
                    mask = ((1 << hi) - 1) & ~((1 << (lo + 1)) - 1)
                    ph = bin(s & mask).count("1")
                    src.append(i)
                    tgt.append(idx[s1 | (1 << p)])
                    sgn.append(-1.0 if ph & 1 else 1.0)
                tab[(p, q)] = (np.array(src), np.array(tgt), np.array(sgn))
        return tab

    # ---- E_pq = sum_sigma a+_p a_q applied to a vector -------------------------------------
    def apply_E(self, p, q, C):
        s, t, g = self.ta[(p, q)]
        Y = np.zeros_like(C)
        Y[t, :] += g[:, None] * C[s, :]
        s, t, g = self.tb[(p, q)]
        Y[:, t] += g[None, :] * C[:, s]
        return Y

    def Dtensor(self, C):
        n = self.n
        D = np.empty((n, n) + C.shape)
        for p in range(n):
            for q in range(n):
                D[p, q] = self.apply_E(p, q, C)
        return D

    def sigma(self, h, eri, C, want_rdm=False):
        """H C in the FCI space (no core energy). h (n,n), eri chemist (pq|rs)."""
        n = self.n
        D = self.Dtensor(C)
        htil = h - 0.5 * np.einsum("prrq->pq", eri)
        G = np.einsum("pqrs,rsij->pqij", eri, D, optimize=True) * 0.5
        G += htil[:, :, None, None] * C[None, None]
        out = np.zeros_like(C)
        for p in range(n):
            for q in range(n):
                out += self.apply_E(p, q, G[p, q])
        if want_rdm:
            return out, D
        return out

    def rdms(self, C, D=None):
        n = self.n
        if D is None:
            D = self.Dtensor(C)
        Df = D.reshape(n * n, -1)
        cf = C.reshape(-1)
        g1 = (Df @ cf).reshape(n, n)  # <E_pq>
        # <E_pq E_rs> = (E_qp C) . (E_rs C)
        DT = D.transpose(1, 0, 2, 3).reshape(n * n, -1)
        EE = (DT @ Df.T).reshape(n, n, n, n)
        g2 = EE - np.einsum("qr,ps->pqrs", np.eye(n), g1)
        return g1, g2

    def dense_H(self, h, eri):
        """Full dense H (only for tiny spaces; used in tests)."""
        N = self.ndet
        H = np.zeros((N, N))
        sh = (len(self.sa), len(self.sb))
        for j in range(N):
            e = np.zeros(N)
            e[j] = 1
            H[:, j] = self.sigma(h, eri, e.reshape(sh)).reshape(-1)
        return H

    # ---- Slater determinants of free orbitals -----------------------------------------------
    def minors(self, Cocc, which):
        lst = self.lista if which == "a" else self.listb
        k = Cocc.shape[1]
        M = np.stack([Cocc[l, :] for l in lst])  # (nstr, k, k)
        return np.linalg.det(M), M

    def cofactors(self, M):
        """cof[s, r, c] of each k x k matrix (robust: explicit minors)."""
        ns, k, _ = M.shape
        if k == 1:
            return np.ones((ns, 1, 1))
        cof = np.empty((ns, k, k))
        rows = np.arange(k)
        for r in range(k):
            rr = np.delete(rows, r)
            for c in range(k):
                cc = np.delete(rows, c)
                sub = M[:, rr][:, :, cc]
                cof[:, r, c] = ((-1) ** (r + c)) * np.linalg.det(sub)
        return cof


# =============================================================================================
# Jastrow-Slater model
# =============================================================================================
class JS:
    """Parameter vector layout: for each channel c (kind 'N'|'m', rank r or 'full'):
      rank r:  V (n,r), lam (r)       full: Jsym packed upper-triangle
    then C (n*nocc) if orbital_phi, then antisymmetric A packed (n(n-1)/2) if rotate.
    """

    def __init__(
        self,
        space,
        h,
        eri,
        e_core,
        channels,
        phi_opt=True,
        rotate=False,
        restricted=True,
        hs_basis_rot=None,
    ):
        self.sp, self.h, self.eri, self.ec = space, h, eri, e_core
        self.ch = channels
        self.phi_opt, self.rotate = phi_opt, rotate
        n = space.n
        self.n = n
        self.nocc = space.na
        assert space.na == space.nb and restricted
        self.slices = []
        o = 0
        for kind, r in channels:
            if r == "full":
                m = n * (n + 1) // 2
            else:
                m = n * r + r
            self.slices.append((o, o + m))
            o += m
        self.oC = o
        self.nC = n * self.nocc if phi_opt else 0
        o += self.nC
        self.oA = o
        self.nA = n * (n - 1) // 2 if rotate else 0
        self.size = o + self.nA
        self.iu = np.triu_indices(n)
        self.ia = np.tril_indices(n, -1)
        self.C0 = None  # fixed Phi orbitals when phi_opt False
        self.nev = 0

    # --- unpack -----------------------------------------------------------------------------
    def Jmat(self, x, ci):
        n = self.n
        kind, r = self.ch[ci]
        a, b = self.slices[ci]
        p = x[a:b]
        if r == "full":
            J = np.zeros((n, n))
            J[self.iu] = p
            J = J + J.T - np.diag(np.diag(J))
            return J
        V = p[: n * r].reshape(n, r)
        lam = p[n * r :]
        return (V * lam) @ V.T

    def Cmat(self, x):
        if self.phi_opt:
            return x[self.oC : self.oC + self.nC].reshape(self.n, self.nocc)
        return self.C0

    def Umat(self, x):
        n = self.n
        if not self.rotate:
            return np.eye(n)
        A = np.zeros((n, n))
        A[self.ia] = x[self.oA :]
        A = A - A.T
        return expm(A), A

    # --- energy + gradient ------------------------------------------------------------------
    def energy_grad(self, x, grad=True):
        sp, n = self.sp, self.n
        self.nev += 1
        Aocc, Bocc = sp.A, sp.B
        # log D
        logd = np.zeros((len(sp.sa), len(sp.sb)))
        Xs = []
        for ci, (kind, r) in enumerate(self.ch):
            s = 1.0 if kind == "N" else -1.0
            J = self.Jmat(x, ci)
            qa = np.einsum("ip,pq,iq->i", Aocc, J, Aocc)
            qb = np.einsum("jp,pq,jq->j", Bocc, J, Bocc)
            cross = Aocc @ J @ Bocc.T
            logd += -0.5 * (qa[:, None] + qb[None, :] + 2 * s * cross)
        logd -= logd.max()
        d = np.exp(logd)
        C = self.Cmat(x)
        pa, Ma = sp.minors(C, "a")
        pb, Mb = (pa, Ma)
        Phi = np.outer(pa, pb)
        psi = d * Phi
        nrm = float((psi * psi).sum())
        if self.rotate:
            U, A = self.Umat(x)
            h = U.T @ self.h @ U
            eri = np.einsum(
                "abcd,ap,bq,cr,ds->pqrs", self.eri, U, U, U, U, optimize=True
            )
        else:
            h, eri = self.h, self.eri
        sig, D = sp.sigma(h, eri, psi, want_rdm=True)
        E = float((psi * sig).sum()) / nrm
        Etot = E + self.ec
        if not grad:
            return Etot
        g = np.zeros(self.size)
        w = sig - E * psi  # (H-E) psi
        # --- Jastrow gradient
        f = psi * w / nrm
        Ai, Bj = Aocc, Bocc
        fa = f.sum(1)
        fb = f.sum(0)
        for ci, (kind, r) in enumerate(self.ch):
            s = 1.0 if kind == "N" else -1.0
            # sum_I f_I x_p x_q with x = a + s b
            S = (
                (Ai.T * fa) @ Ai
                + (Bj.T * fb) @ Bj
                + s * (Ai.T @ f @ Bj + Bj.T @ f.T @ Ai)
            )
            GJ = -S  # dE/dJ_pq treating entries independent (symmetric)
            a, b = self.slices[ci]
            if r == "full":
                gm = GJ + GJ.T - np.diag(np.diag(GJ))
                # packed upper triangle param p_{pq}=J_pq=J_qp (p<q): dE/dp = GJ_pq+GJ_qp
                gg = GJ + GJ.T
                gg[np.diag_indices(n)] = np.diag(GJ)
                g[a:b] = gg[self.iu]
            else:
                p = x[a:b]
                V = p[: n * r].reshape(n, r)
                lam = p[n * r :]
                GJs = 0.5 * (GJ + GJ.T)
                g[a : a + n * r] = (2 * GJs @ V * lam).reshape(-1)
                g[a + n * r : b] = np.einsum("pg,pq,qg->g", V, GJs, V)
        # --- Phi (orbital) gradient: r = d * w / nrm ; dE/dPhi_I = 2 r_I
        if self.phi_opt:
            rr = d * w / nrm
            ga = 2 * (rr @ pb)  # over alpha strings
            gb = 2 * (pa @ rr)  # over beta strings (same list when restricted)
            gstr = ga + gb
            cof = sp.cofactors(Ma)  # (nstr,k,k)
            gC = np.zeros((n, self.nocc))
            for i, l in enumerate(sp.lista):
                gC[l, :] += gstr[i] * cof[i]
            g[self.oC : self.oC + self.nC] = gC.reshape(-1)
        # --- orbital rotation gradient
        if self.rotate:
            g1, g2 = sp.rdms(psi / np.sqrt(nrm), D / np.sqrt(nrm))
            # symmetrize Gamma over the 8-fold symmetry of chemist ERIs
            G2 = g2
            G2s = 0.5 * (G2 + G2.transpose(1, 0, 3, 2))
            G2s = 0.5 * (G2s + G2s.transpose(2, 3, 0, 1))
            G2s = 0.5 * (G2s + G2s.transpose(1, 0, 2, 3))
            G2s = 0.5 * (G2s + G2s.transpose(0, 1, 3, 2))
            g1s = 0.5 * (g1 + g1.T)
            dU = 2 * (self.h @ U @ g1s)
            T = np.einsum(
                "abcd,bq,cr,ds,pqrs->ap", self.eri, U, U, U, G2s, optimize=True
            )
            dU = dU + 2 * T
            M = np.zeros((2 * n, 2 * n))
            M[:n, :n] = A.T
            M[n:, n:] = A.T
            M[:n, n:] = dU
            L = expm(M)[:n, n:]
            gA = L - L.T
            g[self.oA :] = gA[self.ia]
        return Etot, g

    def fg(self, x):
        return self.energy_grad(x, True)
