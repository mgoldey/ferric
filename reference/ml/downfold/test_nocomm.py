"""Dense Fock-space check of nocomm.product/comm (n=6 spin orbitals, 3 electrons)."""

import itertools, numpy as np
from nocomm import product, comm, antisym

n = 6
occ = [0, 1, 2]
gamma = np.array([1.0 if i in occ else 0.0 for i in range(n)])
# Jordan-Wigner dense
I2 = np.eye(2)
Z = np.diag([1.0, -1.0])
lo = np.array([[0, 1.0], [0, 0]])  # annihilator on |1> -> |0>


def kron(*m):
    out = np.array([[1.0]])
    for x in m:
        out = np.kron(out, x)
    return out


ann = [kron(*([Z] * i + [lo] + [I2] * (n - i - 1))) for i in range(n)]
cre = [a.T for a in ann]


def mon(cs, as_):
    """normal-ordered monomial {c1^+ .. ck^+ a_k .. a_1} where as_=[a1..ak] (tensor axis order)"""
    ops = [("c", c) for c in cs] + [("a", a) for a in reversed(as_)]

    def qtype(o):  # True = qp creator
        t, i = o
        v = i not in occ
        return (t == "c") == v

    # stable partition sign
    inv = 0
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            if (not qtype(ops[i])) and qtype(ops[j]):
                inv += 1
    ordered = [o for o in ops if qtype(o)] + [o for o in ops if not qtype(o)]
    M = np.eye(2**n)
    for t, i in ordered:
        M = M @ (cre[i] if t == "c" else ann[i])
    return (-1) ** inv * M


def dense(O):
    M = np.zeros((2**n, 2**n))
    for k, T in O.items():
        if k == 0:
            M += T * np.eye(2**n)
            continue
        for cs in itertools.combinations(range(n), k):
            for as_ in itertools.combinations(range(n), k):
                v = T[cs + as_]
                if v != 0:
                    M += v * mon(cs, list(as_))
    return M


def rand_op(rng, ranks):
    O = {}
    for k in ranks:
        if k == 0:
            O[0] = rng.normal()
            continue
        T = rng.normal(size=(n,) * (2 * k))
        O[k] = antisym(T, k) / 4.0
    return O


rng = np.random.default_rng(1)
A = rand_op(rng, [0, 1, 2])
B = rand_op(rng, [0, 1, 2])
dA, dB = dense(A), dense(B)
P = product(A, B, gamma, maxrank=4)
print("ranks", sorted(P))
print("AB err", np.abs(dense(P) - dA @ dB).max())
C = comm(A, B, gamma, maxrank=4)
print("comm err", np.abs(dense(C) - (dA @ dB - dB @ dA)).max())
# hermitian-ish spot: anti-hermitian sigma
