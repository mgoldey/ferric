"""Fock-space brute-force check of every formula in dualcert.py (n=6 spin orbitals)."""

import numpy as np, sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import dualcert as dc


def fock_ops(n):
    I = np.eye(2)
    Z = np.diag([1.0, -1.0])
    a = np.array([[0, 1.0], [0, 0]])  # annihilation on |0>,|1>: a|1>=|0>
    ops = []
    for p in range(n):
        m = np.eye(1)
        for k in range(n):
            m = np.kron(m, Z if k < p else (a if k == p else I))
        ops.append(m)
    return ops


def main():
    n = 6
    r = 3
    ops = fock_ops(n)
    cr = [o.T for o in ops]
    dim = 2**n
    occ = np.array([bin(i).count("1") for i in range(dim)])
    rng = np.random.default_rng(0)

    # random state with fixed Na=2,Nb=1: basis states with bits; qubit order: kron index bit 0 = orbital 0 (most significant)
    def nelec_a(i):
        bits = [(i >> (n - 1 - k)) & 1 for k in range(n)]
        return sum(bits[:r]), sum(bits[r:])

    sel = [i for i in range(dim) if nelec_a(i) == (2, 1)]
    psi = np.zeros(dim)
    psi[sel] = rng.standard_normal(len(sel))
    psi /= np.linalg.norm(psi)
    exp = lambda O: psi @ O @ psi
    N = 3
    Gam = np.zeros((n,) * 4)
    Q = np.zeros((n,) * 4)
    G = np.zeros((n,) * 4)
    for p in range(n):
        for q in range(n):
            for rr in range(n):
                for s in range(n):
                    Gam[p, q, rr, s] = exp(cr[p] @ cr[q] @ ops[s] @ ops[rr])
                    Q[p, q, rr, s] = exp(ops[p] @ ops[q] @ cr[s] @ cr[rr])
                    G[p, q, rr, s] = exp(cr[p] @ ops[q] @ cr[s] @ ops[rr])
    gam = np.array([[exp(cr[p] @ ops[q]) for q in range(n)] for p in range(n)])
    print("gamma contraction err", abs(dc.gamma_from_Gamma(Gam, N) - gam).max())
    print("Q formula err", abs(dc.Q_full(Gam, gam) - Q).max())
    print("G formula err", abs(dc.G_full(Gam, gam) - G).max())
    # energy functional
    h = rng.standard_normal((r, r))
    h = h + h.T
    eri = rng.standard_normal((r, r, r, r))
    eri = eri + eri.transpose(1, 0, 2, 3)
    eri = eri + eri.transpose(0, 1, 3, 2)
    eri = eri + eri.transpose(2, 3, 0, 1)
    h_so, V = dc.spin_orbital_hamiltonian(h, eri)
    H = sum(h_so[p, q] * cr[p] @ ops[q] for p in range(n) for q in range(n))
    H = H + 0.25 * sum(
        V[p, q, rr, s] * cr[p] @ cr[q] @ ops[s] @ ops[rr]
        for p in range(n)
        for q in range(n)
        for rr in range(n)
        for s in range(n)
    )
    prob = dc.Problem.build(h, eri, 0.0, 2, 1)
    sp = prob.sp
    Dg = sp.gem_from_full(Gam)
    print("energy err", abs(exp(H) - np.sum(prob.Kg * Dg)))
    # <Y,Q> pairing and adjoint
    YQ, YG = dc.random_psd_blocks(sp, rng, block=False)
    M, const = dc.adjoint_matrix(prob, YQ, YG)
    lhs = (
        exp(H) - np.sum(YQ * sp.gem_from_full(Q)) - np.sum(YG * G.reshape(n * n, n * n))
    )
    print("Lagrangian identity err", abs(lhs - (const + np.sum(M * Dg))))


if __name__ == "__main__":
    main()
