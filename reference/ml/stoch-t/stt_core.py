"""Closed-shell numpy CCSD (RI integrals, same as ferric run_ccsd) + per-triple (T) energies."""

import numpy as np, time, os
import ferric


def reference(mol, bs, aux, cache, frozen=0):
    """SCF reference saved by run_ccsd (the exact reference run_ccsd uses) + RI factor B[Q,p,q] (all MOs)."""
    ref = cache + ".npz"
    if not os.path.exists(ref):
        ferric.run_ccsd(mol, bs, aux, save_reference=ref)
    d = np.load(ref, allow_pickle=True)
    C, eps = d["mos_alpha"], d["eps_alpha"]
    ints = ferric.AoIntegrals(mol, bs)
    nocc = ints.nelec // 2
    B = ints.df_mo(aux, C, C)  # (naux, nmo, nmo)
    return dict(C=C, eps=eps, nocc=nocc, B=np.ascontiguousarray(B), ints=ints, mol=mol)


def _es(*a):
    return np.einsum(*a, optimize=True)


def ccsd(eps, B, nocc, frozen=0, tol=1e-11, maxit=100, verbose=False):
    """Closed-shell CCSD, canonical Fock diag(eps), RI integrals B. Active orbitals frozen:nmo.
    Returns dict(t1,t2,ecorr,eps_act,B_act,no,nv)."""
    B = B[:, frozen:, frozen:]
    eps = eps[frozen:]
    no = nocc - frozen
    nmo = len(eps)
    nv = nmo - no
    o, v = slice(0, no), slice(no, nmo)

    def g(p, q, r, s):  # physicist <pq|rs> = (pr|qs)
        return _es("Qpr,Qqs->pqrs", B[:, p, r], B[:, q, s])

    MO = {}
    for name in [
        "oooo",
        "ooov",
        "oovo",
        "oovv",
        "ovvo",
        "ovov",
        "ovvv",
        "ovoo",
        "vvvo",
        "vvvv",
    ]:
        sl = [o if c == "o" else v for c in name]
        MO[name] = g(*sl)
    Fo, Fv = eps[o], eps[v]
    Dia = Fo[:, None] - Fv[None, :]
    Dijab = (
        Fo[:, None, None, None]
        + Fo[None, :, None, None]
        - Fv[None, None, :, None]
        - Fv[None, None, None, :]
    )
    t1 = np.zeros((no, nv))
    t2 = MO["oovv"] / Dijab

    def energy(t1, t2):
        tau = t2 + _es("ia,jb->ijab", t1, t1)
        return 2 * _es("ijab,ijab->", tau, MO["oovv"]) - _es(
            "ijab,ijba->", tau, MO["oovv"]
        )

    e_old = energy(t1, t2)
    hist = []
    for it in range(maxit):
        tau = t2 + _es("ia,jb->ijab", t1, t1)
        taut = t2 + 0.5 * _es("ia,jb->ijab", t1, t1)
        # Fae (off-diagonal part only; diagonal in the denominator)
        Fae = np.zeros((nv, nv))
        Fae += 2 * _es("mf,mafe->ae", t1, MO["ovvv"]) - _es(
            "mf,maef->ae", t1, MO["ovvv"]
        )
        Fae -= 2 * _es("mnaf,mnef->ae", taut, MO["oovv"]) - _es(
            "mnaf,mnfe->ae", taut, MO["oovv"]
        )
        Fmi = np.zeros((no, no))
        Fmi += 2 * _es("ne,mnie->mi", t1, MO["ooov"]) - _es(
            "ne,mnei->mi", t1, MO["oovo"]
        )
        Fmi += 2 * _es("inef,mnef->mi", taut, MO["oovv"]) - _es(
            "inef,mnfe->mi", taut, MO["oovv"]
        )
        Fme = 2 * _es("nf,mnef->me", t1, MO["oovv"]) - _es(
            "nf,mnfe->me", t1, MO["oovv"]
        )
        Wmnij = (
            MO["oooo"]
            + _es("je,mnie->mnij", t1, MO["ooov"])
            + _es("ie,mnej->mnij", t1, MO["oovo"])
            + _es("ijef,mnef->mnij", tau, MO["oovv"])
        )
        Wmbej = (
            MO["ovvo"]
            + _es("jf,mbef->mbej", t1, MO["ovvv"])
            - _es("nb,mnej->mbej", t1, MO["oovo"])
        )
        tmp = 0.5 * t2 + _es("jf,nb->jnfb", t1, t1)
        Wmbej -= _es("jnfb,mnef->mbej", tmp, MO["oovv"])
        Wmbej += _es("njfb,mnef->mbej", t2, MO["oovv"]) - 0.5 * _es(
            "njfb,mnfe->mbej", t2, MO["oovv"]
        )
        Wmbje = (
            -MO["ovov"]
            - _es("jf,mbfe->mbje", t1, MO["ovvv"])
            + _es("nb,mnje->mbje", t1, MO["ooov"])
        )
        Wmbje += _es("jnfb,mnfe->mbje", tmp, MO["oovv"])
        Zmbij = _es("mbef,ijef->mbij", MO["ovvv"], tau)
        # T1
        r1 = np.zeros((no, nv))
        r1 += _es("ie,ae->ia", t1, Fae) - _es("ma,mi->ia", t1, Fmi)
        r1 += 2 * _es("imae,me->ia", t2, Fme) - _es("imea,me->ia", t2, Fme)
        r1 += 2 * _es("nf,nafi->ia", t1, MO["ovvo"]) - _es(
            "nf,naif->ia", t1, MO["ovov"]
        )
        r1 += 2 * _es("mief,maef->ia", t2, MO["ovvv"]) - _es(
            "mife,maef->ia", t2, MO["ovvv"]
        )
        r1 -= 2 * _es("mnae,nmei->ia", t2, MO["oovo"]) - _es(
            "mnae,nmie->ia", t2, MO["ooov"]
        )
        # T2
        tmp = _es("ijae,be->ijab", t2, Fae) - 0.5 * _es(
            "ijae,be->ijab", t2, _es("mb,me->be", t1, Fme)
        )
        r2 = tmp + tmp.transpose(1, 0, 3, 2)
        tmp = _es("imab,mj->ijab", t2, Fmi) + 0.5 * _es(
            "imab,jm->ijab", t2, _es("je,me->jm", t1, Fme)
        )
        r2 -= tmp + tmp.transpose(1, 0, 3, 2)
        r2 += MO["oovv"]
        r2 += _es("mnab,mnij->ijab", tau, Wmnij)
        r2 += _es("ijef,abef->ijab", tau, MO["vvvv"])
        tmp = _es("ma,mbij->ijab", t1, Zmbij)
        r2 -= tmp + tmp.transpose(1, 0, 3, 2)
        tmp = _es("imae,mbej->ijab", t2 - t2.transpose(0, 1, 3, 2), Wmbej)
        tmp += _es("imae,mbej->ijab", t2, Wmbej + Wmbje.transpose(0, 1, 3, 2))
        tmp += _es("mjae,mbie->ijab", t2, Wmbje)
        r2 += tmp + tmp.transpose(1, 0, 3, 2)
        tmp = _es("ie,ma->imea", t1, t1)
        tmp = _es("imea,mbej->ijab", tmp, MO["ovvo"])
        r2 -= tmp + tmp.transpose(1, 0, 3, 2)
        tmp = _es("ie,mb->imeb", t1, t1)
        tmp = _es("imeb,maje->ijab", tmp, MO["ovov"])
        r2 -= tmp + tmp.transpose(1, 0, 3, 2)
        tmp = _es("ie,abej->ijab", t1, MO["vvvo"])
        r2 += tmp + tmp.transpose(1, 0, 3, 2)
        tmp = _es("ma,mbij->ijab", t1, MO["ovoo"])
        r2 -= tmp + tmp.transpose(1, 0, 3, 2)
        t1n = r1 / Dia
        t2n = r2 / Dijab
        # DIIS-free damping not needed; simple Jacobi + DIIS below
        e = energy(t1n, t2n)
        dt = max(np.abs(t1n - t1).max(), np.abs(t2n - t2).max())
        vec = np.concatenate([t1n.ravel(), t2n.ravel()])
        err = vec - np.concatenate([t1.ravel(), t2.ravel()])
        hist.append((vec, err))
        hist[:] = hist[-8:]
        if len(hist) >= 3:
            n = len(hist)
            Bm = -np.ones((n + 1, n + 1))
            Bm[n, n] = 0
            for a in range(n):
                for b in range(n):
                    Bm[a, b] = hist[a][1] @ hist[b][1]
            rhs = np.zeros(n + 1)
            rhs[n] = -1
            try:
                c = np.linalg.solve(Bm, rhs)[:n]
                vec = sum(ci * h[0] for ci, h in zip(c, hist))
            except np.linalg.LinAlgError:
                pass
        t1 = vec[: t1.size].reshape(t1.shape)
        t2 = vec[t1.size :].reshape(t2.shape)
        if verbose:
            print(it, e, dt)
        if dt < tol and abs(e - e_old) < tol * 1e-2:
            break
        e_old = e
    return dict(t1=t1, t2=t2, ecorr=e, eps=eps, B=B, no=no, nv=nv, iters=it + 1)


PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
INVP = [tuple(np.argsort(p)) for p in PERMS]


class Triples:
    """Holds the integrals/amplitudes (T) needs and evaluates e_ijk (sum over all abc) for one ordered triple.
    E_(T) = sum over ALL ordered (i,j,k) of e_ijk (closed-shell, Rendell-Lee-Komornicki form)."""

    def __init__(self, res):
        B, no, nv = res["B"], res["no"], res["nv"]
        self.no, self.nv, self.eps = no, nv, res["eps"]
        self.t1, self.t2 = res["t1"], res["t2"]
        Bov = B[:, :no, no:]
        self.ovov = np.einsum("Qia,Qjb->iajb", Bov, Bov, optimize=True)  # (ia|jb)
        self.ovvv = np.einsum(
            "Qia,Qbd->iabd", Bov, B[:, no:, no:], optimize=True
        )  # (ia|bd)
        self.ovoo = np.einsum(
            "Qia,Qjl->iajl", Bov, B[:, :no, :no], optimize=True
        )  # (ia|jl)
        self.ev = self.eps[no:]
        self.eo = self.eps[:no]

    def _w(self, i, j, k, S):
        """w[a,b,c] = sum_d (ia|bd) t_kj^{cd} - sum_l (kc|jl) t_il^{ab}, a,b,c restricted to S (None = all)."""
        t2, ovvv, ovoo = self.t2, self.ovvv, self.ovoo
        if S is None:
            x1 = (ovvv[i].reshape(-1, self.nv) @ t2[k, j].T).reshape(
                self.nv, self.nv, self.nv
            )
            x2 = np.einsum("cl,lab->abc", ovoo[k, :, j, :], t2[i], optimize=True)
        else:
            x1 = np.einsum(
                "abd,cd->abc", ovvv[i][np.ix_(S, S)], t2[k, j][S], optimize=True
            )
            x2 = np.einsum(
                "cl,lab->abc", ovoo[k, :, j, :][S], t2[i][:, S][:, :, S], optimize=True
            )
        return x1 - x2

    def e_ijk(self, i, j, k, S=None):
        idx = (i, j, k)
        W = 0
        for P, Q in zip(PERMS, INVP):
            W = W + np.transpose(self._w(idx[P[0]], idx[P[1]], idx[P[2]], S), Q)
        sl = slice(None) if S is None else S
        t1, ovov = self.t1, self.ovov

        def sub(x, ax):  # restrict virtual axes
            return x

        if S is None:
            t1i, t1j, t1k = t1[i], t1[j], t1[k]
            jbkc, iakc, iajb = ovov[j, :, k, :], ovov[i, :, k, :], ovov[i, :, j, :]
            ev = self.ev
        else:
            t1i, t1j, t1k = t1[i][S], t1[j][S], t1[k][S]
            jbkc = ovov[j, :, k, :][np.ix_(S, S)]
            iakc = ovov[i, :, k, :][np.ix_(S, S)]
            iajb = ovov[i, :, j, :][np.ix_(S, S)]
            ev = self.ev[S]
        V = (
            W
            + np.einsum("a,bc->abc", t1i, jbkc)
            + np.einsum("b,ac->abc", t1j, iakc)
            + np.einsum("c,ab->abc", t1k, iajb)
        )
        D = (
            self.eo[i]
            + self.eo[j]
            + self.eo[k]
            - ev[:, None, None]
            - ev[None, :, None]
            - ev[None, None, :]
        )
        # per-ordered-triple e is not permutation symmetric; symmetrize over the 6 orderings of (ijk)
        # (W, V of a permuted triple are axis permutations of W, V), so e_ijk below is
        # (1/6) sum_sigma e(sigma(ijk)) and  E_(T) = sum_{unique i<=j<=k} mult * e_ijk.
        e = 0.0
        for Q in INVP:
            Wq, Vq, Dq = W.transpose(Q), V.transpose(Q), D.transpose(Q)
            X = 4 * Wq + Wq.transpose(2, 0, 1) + Wq.transpose(1, 2, 0)
            Y = Vq - Vq.transpose(2, 1, 0)
            e += np.sum(X * Y / Dq) / 3.0
        return float(e / 6.0)


def unique_triples(no):
    """i<=j<=k with ordered-multiplicity weights (6,3,1)."""
    T, wts = [], []
    for i in range(no):
        for j in range(i, no):
            for k in range(j, no):
                T.append((i, j, k))
                wts.append(6 if len({i, j, k}) == 3 else (1 if i == j == k else 3))
    return np.array(T), np.array(wts, dtype=float)
