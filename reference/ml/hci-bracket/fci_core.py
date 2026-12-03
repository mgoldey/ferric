"""Dense-oracle determinant machinery for the HCI-bracket study.

Everything here works on the FULL Ms=0 determinant grid C[alpha_string, beta_string]
(small enough for H2O 6-31G/12o: 245k dets, N2 6-31G/12o: 627k dets), with an
exact full-space sigma = H C (Knowles-Handy form, sparse E_pq on strings).
A selected space is just a boolean mask on that grid, so the variance
<H^2> - <H>^2 of a selected-space wavefunction is EXACT (H psi is formed on the
whole first-order interacting space, as HCI does) and any lower bound can be
checked against the FCI oracle.
"""

from __future__ import annotations

import itertools
import os

import numpy as np
import scipy.sparse as sp


def integrals(name):
    """(h, eri, ecore, nalpha) from ferric, cached in cache/<name>.npz."""
    here = os.path.dirname(os.path.abspath(__file__))
    cache = os.path.join(here, "cache", f"ints_{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["h"], z["eri"], float(z["ecore"]), int(z["na"])
    import ferric
    from ferric import BasisSet, Molecule, fcidump, run_rhf

    if name == "h2o":
        mol = Molecule.from_arrays(
            ["O", "H", "H"], [[0, 0, 0], [0, 0.757, 0.587], [0, -0.757, 0.587]]
        )
        n_core, n_act, na = 1, 12, 4
    elif name.startswith("n2_"):  # n2_<r in A>
        r = float(name[3:])
        mol = Molecule.from_arrays(["N", "N"], [[0, 0, 0], [0, 0, r]])
        n_core, n_act, na = (
            2,
            12,
            5,
        )  # 6-31G: 18 orbitals, 2 core frozen, top 4 virtuals dropped
    else:
        raise ValueError(name)
    bs = BasisSet.bundled("6-31g")
    rh = run_rhf(mol, bs)
    h, eri, ec = fcidump.integrals(mol, bs, rh.mo_coefficients(), n_core, n_act)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, h=h, eri=eri, ecore=ec, na=na, ehf=rh.energy)
    return h, eri, ec, na


class Space:
    def __init__(self, h, eri, ecore, na):
        n = h.shape[0]
        self.n, self.na, self.ecore = n, na, ecore
        self.h, self.eri = h, eri
        strs = [sum(1 << i for i in c) for c in itertools.combinations(range(n), na)]
        self.strs = np.array(strs, dtype=np.int64)
        ns = len(strs)
        self.ns = ns
        index = {s: i for i, s in enumerate(strs)}
        # occupation matrix
        occ = np.zeros((ns, n))
        for i, s in enumerate(strs):
            for p in range(n):
                if s >> p & 1:
                    occ[i, p] = 1.0
        self.occ = occ
        # E_pq triplets
        new_l, old_l, pq_l, sg_l = [], [], [], []
        for old, s in enumerate(strs):
            for q in range(n):
                if not (s >> q) & 1:
                    continue
                s1 = s ^ (1 << q)
                for p in range(n):
                    if p != q and (s1 >> p) & 1:
                        continue
                    t = s1 | (1 << p)
                    if p == q:
                        sign = 1.0
                    else:
                        lo, hi = (p, q) if p < q else (q, p)
                        mask = ((1 << hi) - 1) & ~((1 << (lo + 1)) - 1)
                        sign = -1.0 if bin(s & mask).count("1") % 2 else 1.0
                        # sign of a+_p a_q: count occupied strictly between p and q (in s)
                    new_l.append(index[t])
                    old_l.append(old)
                    pq_l.append(p * n + q)
                    sg_l.append(sign)
        new_a, old_a = np.array(new_l), np.array(old_l)
        pq_a, sg_a = np.array(pq_l), np.array(sg_l)
        n2 = n * n
        self.Ev = sp.csr_matrix((sg_a, (pq_a * ns + new_a, old_a)), shape=(n2 * ns, ns))
        self.Eh = sp.csr_matrix((sg_a, (new_a, pq_a * ns + old_a)), shape=(ns, n2 * ns))
        # effective one-electron
        self.hp = h - 0.5 * np.einsum("pqqs->ps", eri)
        self.eri2 = eri.reshape(n2, n2)
        # diagonal
        J = np.einsum("iijj->ij", eri)
        K = np.einsum("ijji->ij", eri)
        hd = np.diag(h)
        o = occ
        a1 = o @ hd + 0.5 * np.einsum("ip,pq,iq->i", o, J - K, o)
        diag = a1[:, None] + a1[None, :] + o @ J @ o.T
        self.diag = diag + ecore  # total energy of each determinant
        self.N = ns * ns

    def sigma(self, C):
        """H C (total Hamiltonian incl. ecore) for C of shape (ns, ns)."""
        ns, n2 = self.ns, self.n * self.n
        Da = (self.Ev @ C).reshape(n2, ns * ns)
        Db = (self.Ev @ C.T).reshape(n2, ns, ns).transpose(0, 2, 1).reshape(n2, ns * ns)
        D = Da + Db
        del Da, Db
        G = 0.5 * (self.eri2 @ D)
        del D
        G += self.hp.reshape(n2, 1) * C.reshape(1, -1)
        G3 = G.reshape(n2, ns, ns)
        sa = self.Eh @ G3.reshape(n2 * ns, ns)
        sb = (self.Eh @ G3.transpose(0, 2, 1).reshape(n2 * ns, ns)).T
        return sa + sb + self.ecore * C

    def hf_index(self):
        i = int(np.where(self.strs == (1 << self.na) - 1)[0][0])
        return i


def lowest(space, k, v0=None, tol=1e-10, mask=None):
    """k lowest eigenpairs of H (full grid, or restricted to boolean flat `mask`)."""
    from scipy.sparse.linalg import LinearOperator, eigsh

    ns = space.ns
    if mask is None:
        N = space.N

        def mv(x):
            return space.sigma(x.reshape(ns, ns)).ravel()

        idx = None
    else:
        idx = np.flatnonzero(mask)
        N = len(idx)
        buf = np.zeros(space.N)

        def mv(x):
            buf[:] = 0.0
            buf[idx] = x
            return space.sigma(buf.reshape(ns, ns)).ravel()[idx]

    if N <= 2:
        raise ValueError
    op = LinearOperator((N, N), matvec=mv, dtype=float)
    kk = min(k, N - 2)
    w, v = eigsh(op, k=kk, which="SA", v0=v0, tol=tol, ncv=min(N, max(2 * kk + 20, 30)))
    o = np.argsort(w)
    return w[o], v[:, o]
