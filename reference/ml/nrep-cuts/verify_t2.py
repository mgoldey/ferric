"""Fock-space brute-force verification of the M1/M2 maps (n=6 spin orbitals random (2,1)-electron state, and
H4 FCI: exact M1/M2 PSD, contraction identity)."""

import numpy as np, sys
import dualcert as dc, nrep
from verify_maps import fock_ops


def run(n, r, na, nb, psi_fn):
    ops = fock_ops(n)
    cr = [o.T for o in ops]
    psi = psi_fn(ops, cr)
    exp = lambda O: psi @ O @ psi
    sp = dc.Space(n, na, nb)
    T2 = nrep.T2Space(sp)
    Gam2 = np.zeros((n,) * 4)
    for p in range(n):
        for q in range(n):
            for a in range(n):
                for b in range(n):
                    Gam2[p, q, a, b] = exp(cr[p] @ cr[q] @ ops[b] @ ops[a])
    Gam3 = np.zeros((n,) * 6)
    import itertools

    for t1 in T2.triples:
        for t2 in T2.triples:
            # only need sorted triples
            v = exp(
                cr[t1[0]] @ cr[t1[1]] @ cr[t1[2]] @ ops[t2[2]] @ ops[t2[1]] @ ops[t2[0]]
            )
            Gam3[t1 + t2] = v
    z = T2.z_from_rdms(Gam2, Gam3)
    err_c = abs(T2.contraction() @ z).max()
    worst = 0
    mineig = 0
    Mb = T2.M_blocks(z)
    for kind in ("M1", "M2"):
        for ci, idx in enumerate(T2.classes):
            Bs = [cr[T2.ops[i][0]] @ cr[T2.ops[i][1]] @ ops[T2.ops[i][2]] for i in idx]
            if kind == "M1":
                Md = np.array([[exp(a.T @ b) for b in Bs] for a in Bs])
            else:
                Md = np.array([[exp(a @ b.T) for b in Bs] for a in Bs])
            worst = max(worst, abs(Md - Mb[(kind, ci)]).max())
            mineig = min(mineig, np.linalg.eigvalsh(Md).min())
    print(
        "n=%d dims %s  nz=%d  contraction err %.2e  max |M_map - M_brute| %.2e  min eig brute %.2e"
        % (n, T2.dims(), T2.nz, err_c, worst, mineig)
    )


def rand_state(na, nb, n, r):
    def f(ops, cr):
        rng = np.random.default_rng(1)
        dim = 2**n
        bits = lambda i: [(i >> (n - 1 - k)) & 1 for k in range(n)]
        sel = [
            i for i in range(dim) if sum(bits(i)[:r]) == na and sum(bits(i)[r:]) == nb
        ]
        psi = np.zeros(dim)
        psi[sel] = rng.standard_normal(len(sel))
        return psi / np.linalg.norm(psi)

    return f


if __name__ == "__main__":
    run(6, 3, 2, 1, rand_state(2, 1, 6, 3))
    run(6, 3, 2, 2, rand_state(2, 2, 6, 3))
    run(8, 4, 2, 2, rand_state(2, 2, 8, 4)) if "--big" in sys.argv else None
