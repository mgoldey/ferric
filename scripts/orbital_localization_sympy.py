#!/usr/bin/env python3
"""Proof of the orbital-localization equations (book section
``orbital-localization``; ``crates/ferric-mo/src/localize``).

C1  one plane rotation: for p = 2 the pair functional is
    const + a cos 4t + b sin 4t with the kernel's (a, b), so 4t =
    atan2(b, a) is its maximum
C2  p = 4: dF/dt at t = 0 is 2b, so a converged sweep (angle 0) is a
    stationary point
C3  p = 4: d2F/dt2 at t = 0 is -8a, so 4t = atan2(b, a) is the maximum of
    the one-frequency model (a cos 4t + b sin 4t)/2 with F's derivatives
C4  intrinsic atomic orbitals span the occupied orbitals, so their atomic
    populations sum to the identity
C5  the pivoted Cholesky factor L of D = C C^T is a rotation of C
C6  the p = 4 (a, b) with q_ii - q_jj factored out, as the code computes them,
    equal the expanded ones
C7  the generator gradient and the Hessian-vector product are the first and
    second derivatives of F along exp(s K), at p = 2 and p = 4

Recorded mutations (test_derivation_scripts.py; each turns its check red):
  C1  halve the kernel's p = 2 b
  C2  flip the sign of the q_jj cube in the p = 4 b
  C3  weaken the p = 4 a's coupling coefficient from 6 to 2
  C4  drop the projector on the depolarized orbitals from the IAO formula
  C6  flip the sign of the cross term in the factored p = 4 pair
  C7  drop the factor 2 of the [V, Q] term of the Hessian
"""

import sys

import numpy as np
import sympy as sp

FAILED = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + f"[{name}]")
    if not ok:
        FAILED.append(name)


def kernel_ab_two(ops):
    """(a, b) of ``pair_ab`` for p = 2."""
    a, b = 0, 0
    for qii, qjj, q, w in ops:
        d = (qii - qjj) / 2
        a += w * (d * d - q * q)
        b += w * 2 * d * q
    return a, b


def kernel_ab_four(qii, qjj, q, w=1):
    """(a, b) of ``pair_ab`` for p = 4, one operator."""
    a = w * (
        qii**4 + qjj**4 - 6 * (qii**2 + qjj**2) * q**2 - qii * qjj * (qii**2 + qjj**2)
    )
    b = w * 4 * q * (qii**3 - qjj**3)
    return a, b


def rotated(qii, qjj, q, t):
    """Diagonal elements after i' = c i + s j, j' = -s i + c j."""
    c, s = sp.cos(t), sp.sin(t)
    return (
        c * c * qii + 2 * c * s * q + s * s * qjj,
        s * s * qii - 2 * c * s * q + c * c * qjj,
    )


def c1():
    t = sp.symbols("t", real=True)
    ops = [sp.symbols(f"x{k} y{k} z{k} w{k}", real=True) for k in range(2)]
    f = 0
    for qii, qjj, q, w in ops:
        ni, nj = rotated(qii, qjj, q, t)
        f += w * (ni**2 + nj**2)
    a, b = kernel_ab_two(ops)
    const = f.subs(t, 0) - a
    diff = f - const - (a * sp.cos(4 * t) + b * sp.sin(4 * t))
    check("C1", sp.simplify(sp.expand_trig(diff).rewrite(sp.exp)) == 0)


def c2():
    t = sp.symbols("t", real=True)
    qii, qjj, q = sp.symbols("qii qjj q", real=True)
    ni, nj = rotated(qii, qjj, q, t)
    deriv = sp.diff(ni**4 + nj**4, t).subs(t, 0)
    _, b = kernel_ab_four(qii, qjj, q)
    check("C2", sp.expand(deriv - 2 * b) == 0)


def c3():
    t = sp.symbols("t", real=True)
    qii, qjj, q = sp.symbols("qii qjj q", real=True)
    ni, nj = rotated(qii, qjj, q, t)
    second = sp.diff(ni**4 + nj**4, t, 2).subs(t, 0)
    a, _ = kernel_ab_four(qii, qjj, q)
    check("C3", sp.expand(second + 8 * a) == 0)


def orth(c, s):
    w, v = np.linalg.eigh(c.T @ s @ c)
    return c @ (v / np.sqrt(w)) @ v.T


def c4():
    rng = np.random.default_rng(3)
    nao, nmin, nocc = 12, 6, 3
    big = rng.standard_normal((nao + nmin, 40))
    big /= np.linalg.norm(big, axis=1)[:, None]
    s = big @ big.T
    s1, s12, s2 = s[:nao, :nao], s[:nao, nao:], s[nao:, nao:]
    occ = orth(rng.standard_normal((nao, nocc)), s1)
    p12 = np.linalg.solve(s1, s12)
    ctil = orth(p12 @ np.linalg.solve(s2, s12.T @ occ), s1)

    def project(c, m):
        return c @ (c.T @ (s1 @ m))

    tp = project(ctil, p12)
    op = project(occ, p12)
    otp = project(occ, tp)
    a_iao = p12 + 2 * otp - op - tp
    iao = orth(a_iao, s1)
    x = iao.T @ s1 @ occ
    check("C4", np.abs(x.T @ x - np.eye(nocc)).max() < 1e-9)


def pivoted_cholesky(m, rank):
    d = np.diag(m).copy()
    lt = np.zeros((rank, len(m)))
    for k in range(rank):
        j = int(np.argmax(d))
        lt[k] = (m[j] - lt[:k, j] @ lt[:k]) / np.sqrt(d[j])
        d -= lt[k] ** 2
        d[j] = -np.inf
    return lt.T


def c5():
    rng = np.random.default_rng(11)
    nao, n = 9, 4
    g = rng.standard_normal((nao, nao))
    s = g @ g.T + nao * np.eye(nao)
    c = orth(rng.standard_normal((nao, n)), s)
    ell = pivoted_cholesky(c @ c.T, n)
    q = c.T @ s @ ell
    check(
        "C5",
        np.abs(q.T @ q - np.eye(n)).max() < 1e-9 and np.abs(c @ q - ell).max() < 1e-9,
    )


def factored_ab_four(qii, qjj, q):
    """(a, b) of ``pair_terms`` for p = 4."""
    d = qii - qjj
    s = qii**2 + qii * qjj + qjj**2
    return d * d * s - 6 * (qii**2 + qjj**2) * q * q, 4 * q * d * s


def c6():
    qii, qjj, q = sp.symbols("qii qjj q", real=True)
    pairs = zip(factored_ab_four(qii, qjj, q), kernel_ab_four(qii, qjj, q), strict=True)
    check("C6", all(sp.expand(x - y) == 0 for x, y in pairs))


def comm(a, b):
    return a * b - b * a


def generator_derivatives(m, k, p):
    """(tr(Gamma k), tr(M k)) of ``Functional::gradient`` and ``hessian_vec``."""
    n = m.shape[0]
    half_slope = sp.diag(*[sp.Rational(p, 2) * m[i, i] ** (p - 1) for i in range(n)])
    a = comm(m, k)
    v = sp.diag(
        *[sp.Rational(p * (p - 1), 2) * m[i, i] ** (p - 2) * a[i, i] for i in range(n)]
    )
    e = comm(k, half_slope)
    mat = 2 * comm(v, m) + comm(e, m) + comm(half_slope, a)
    return (2 * comm(half_slope, m) * k).trace(), (mat * k).trace()


def c7():
    n = 3
    m = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"m{min(i, j)}{max(i, j)}"))
    u, v, w = sp.symbols("u v w")
    k = sp.Matrix([[0, u, v], [-u, 0, w], [-v, -w, 0]])
    first = comm(m, k)
    second = comm(first, k)  # Q -> Q + s [Q,K] + s^2/2 [[Q,K],K]
    ok = True
    for p in (2, 4):
        slope, curvature = generator_derivatives(m, k, p)
        d1 = sum(p * m[i, i] ** (p - 1) * first[i, i] for i in range(n))
        d2 = sum(
            p * (p - 1) * m[i, i] ** (p - 2) * first[i, i] ** 2
            + p * m[i, i] ** (p - 1) * second[i, i]
            for i in range(n)
        )
        ok = ok and sp.expand(slope - d1) == 0 and sp.expand(curvature - d2) == 0
    check("C7", ok)


if __name__ == "__main__":
    for f in (c1, c2, c3, c4, c5, c6, c7):
        f()
    sys.exit(1 if FAILED else 0)
