"""Dense Jordan-Wigner Fock space for small n (<= ~12 spin orbitals): exact solves of normal-ordered
operators of any rank (used for FCI-in-P with/without 3-body terms)."""

import itertools, numpy as np
import scipy.sparse as sp


class Fock:
    def __init__(self, n, occ):
        self.n, self.occ = n, list(occ)
        I2 = sp.identity(2, format="csr")
        Z = sp.diags([1.0, -1.0]).tocsr()
        lo = sp.csr_matrix(np.array([[0, 1.0], [0, 0]]))

        def kron(ms):
            out = sp.identity(1, format="csr")
            for x in ms:
                out = sp.kron(out, x, format="csr")
            return out

        self.ann = [kron([Z] * i + [lo] + [I2] * (n - i - 1)) for i in range(n)]
        self.cre = [a.T.tocsr() for a in self.ann]
        self.dim = 2**n

    def mon(self, cs, as_):
        ops = [("c", c) for c in cs] + [("a", a) for a in reversed(as_)]

        def qtype(o):
            t, i = o
            return (t == "c") == (i not in self.occ)

        inv = sum(
            1
            for i in range(len(ops))
            for j in range(i + 1, len(ops))
            if (not qtype(ops[i])) and qtype(ops[j])
        )
        ordered = [o for o in ops if qtype(o)] + [o for o in ops if not qtype(o)]
        M = sp.identity(self.dim, format="csr")
        for t, i in ordered:
            M = M @ (self.cre[i] if t == "c" else self.ann[i])
        return (-1) ** inv * M

    def dense(self, O, tol=1e-14):
        M = sp.csr_matrix((self.dim, self.dim))
        for k, T in O.items():
            if k == 0:
                M = M + T * sp.identity(self.dim, format="csr")
                continue
            for cs in itertools.combinations(range(self.n), k):
                for as_ in itertools.combinations(range(self.n), k):
                    v = T[cs + as_]
                    if abs(v) > tol:
                        M = M + v * self.mon(cs, list(as_))
        return M

    def sector(self, nel):
        idx = [i for i in range(self.dim) if bin(i).count("1") == nel]
        return np.array(idx)

    def ground(self, O, nel, sz=None, k=1):
        M = self.dense(O)
        idx = self.sector(nel)
        Ms = M[idx][:, idx].toarray()
        w = np.linalg.eigvalsh(0.5 * (Ms + Ms.T))
        return w[:k], np.abs(Ms - Ms.T).max()
