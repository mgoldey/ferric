#!/usr/bin/env python3
"""One-centre Coulomb integrals and bounds behind the generated auxiliary sets.

Theory: book/src/06-density-fitting/06-atomic-cholesky.md; code:
crates/ferric-core/src/basis/acd.rs.

The Coulomb integral of r^l exp(-p r^2) Y_LM with r^m exp(-q r^2) Y_LM, for
l = L + 2i and m = L + 2j, is

  (pi/2) sum_{s<=i, t<=j} (i!/s!) (j!/t!) Gamma(L+s+t+1/2)
         / (p^{i-s+1} q^{j-t+1} (p+q)^{L+s+t+1/2}).                      (R)

Claims
  1  (R) with i = j = 0 equals the momentum-space integral, L = 0..5
     (symbolic).
  2  (R) equals (-d/dp)^i (-d/dq)^j of its i = j = 0 value, L = 0..3,
     i, j = 0..2 (symbolic).
  3  (R) equals the double radial integral with the kernel
     4 pi/(2L+1) r<^L / r>^{L+1} (mpmath quadrature, independent of 1 and 2).
  4  sum_{ma,mb,M} <Y_LM|Y_a,ma Y_b,mb>^2 = (2a+1)(2b+1)/(4 pi) <a0 b0|L0>^2
     for a, b = 0..3, and it is zero unless L = a+b mod 2 (exact Gaunt
     coefficients). So the products have no channel a Cartesian shell of
     a+b lacks, and the weighted trace bounds every single product.
  5  Pivoted Cholesky of a metric with a right-hand side: the residual norm
     falls by y_n^2 per pivot, and back substitution gives the least-squares
     coefficients (numpy, against a direct solve).

Mutations (each turns the script red, marker "FAIL"):
  - Gamma(L+s+t+1/2) -> Gamma(L+s+t+3/2) in radial() (claims 1, 2 and 3 fail);
  - 4 pi -> 2 pi in the trace of claim 4.

Run: python3 scripts/acd_auxiliary_sympy.py
"""

import itertools
import sys

import mpmath as mp
import numpy as np
import sympy as sp
from sympy.physics.quantum.cg import CG
from sympy.physics.wigner import gaunt

FAILED = []


def check(cond, msg):
    print(f"{'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        FAILED.append(msg)


def radial(big_l, i, j, p, q):
    total = 0
    for s, t in itertools.product(range(i + 1), range(j + 1)):
        c = (
            sp.ff(i, i - s)
            * sp.ff(j, j - t)
            * sp.gamma(big_l + s + t + sp.Rational(1, 2))
        )
        total += c / (
            p ** (i - s + 1) * q ** (j - t + 1) * (p + q) ** (big_l + s + t + sp.S.Half)
        )
    return sp.pi / 2 * total


P, Q, K = sp.symbols("p q k", positive=True)


def claim1():
    print("\n=== 1  equal powers: momentum space")
    for big_l in range(6):
        # Transform of r^L exp(-p r^2) Y_LM: (pi/p)^(3/2) (k/2p)^L exp(-k^2/4p) Y_LM.
        front = (sp.pi / P) ** sp.Rational(3, 2) * (sp.pi / Q) ** sp.Rational(3, 2)
        front = (
            front / ((2 * P) ** big_l * (2 * Q) ** big_l) * 4 * sp.pi / (2 * sp.pi) ** 3
        )
        a = sp.symbols("a", positive=True)
        integral = sp.integrate(K ** (2 * big_l) * sp.exp(-a * K**2), (K, 0, sp.oo))
        value = front * integral.subs(a, (P + Q) / (4 * P * Q))
        ratio = sp.simplify(
            sp.powsimp(sp.powdenest(value / radial(big_l, 0, 0, P, Q), force=True))
        )
        check(ratio == 1, f"L = {big_l}")


def claim2():
    print("\n=== 2  higher powers of r: exponent derivatives")
    for big_l in range(4):
        ok = True
        for i, j in itertools.product(range(3), repeat=2):
            d = radial(big_l, 0, 0, P, Q)
            for _ in range(i):
                d = -sp.diff(d, P)
            for _ in range(j):
                d = -sp.diff(d, Q)
            ok &= (
                sp.simplify((d - radial(big_l, i, j, P, Q)) * (P + Q) ** sp.S.Half) == 0
            )
        check(ok, f"L = {big_l}, i, j = 0..2")


def claim3():
    print("\n=== 3  the double radial integral, by quadrature")
    mp.mp.dps = 20
    for big_l, i, j in [(0, 0, 0), (0, 1, 1), (1, 0, 2), (2, 1, 0), (3, 1, 1)]:
        p, q = mp.mpf("0.7"), mp.mpf("1.9")
        l, m = big_l + 2 * i, big_l + 2 * j

        def inner(r, big_l=big_l, m=m, q=q):
            near = mp.quad(lambda x: x ** (m + 2 + big_l) * mp.exp(-q * x * x), [0, r])
            far = mp.quad(
                lambda x: x ** (m + 1 - big_l) * mp.exp(-q * x * x), [r, r + 3, mp.inf]
            )
            return near / r ** (big_l + 1) + far * r**big_l

        outer = mp.quad(
            lambda r, l=l, p=p: r ** (l + 2) * mp.exp(-p * r * r) * inner(r),
            [0, 1, 3, 8],
        )
        value = 4 * mp.pi / (2 * big_l + 1) * outer
        closed = mp.mpf(
            sp.N(radial(big_l, i, j, sp.Rational(7, 10), sp.Rational(19, 10)), 20)
        )
        check(
            abs(value / closed - 1) < 1e-10,
            f"L, i, j = {big_l}, {i}, {j}: {mp.nstr(value, 12)}",
        )


def claim4():
    print("\n=== 4  angular weight of a channel")
    for a, b in itertools.combinations_with_replacement(range(4), 2):
        ok = True
        for big_l in range(a + b + 2):
            total = sum(
                gaunt(a, b, big_l, ma, mb, -ma - mb) ** 2
                for ma in range(-a, a + 1)
                for mb in range(-b, b + 1)
                if abs(ma + mb) <= big_l
            )
            cg = CG(a, 0, b, 0, big_l, 0).doit() if abs(a - b) <= big_l <= a + b else 0
            trace = sp.Integer((2 * a + 1) * (2 * b + 1)) / (4 * sp.pi) * cg**2
            ok &= sp.simplify(total - trace) == 0
            ok &= (a + b + big_l) % 2 == 0 or total == 0
        check(ok, f"a, b = {a}, {b}")


def claim5():
    print("\n=== 5  the fit from a pivoted Cholesky decomposition")
    rng = np.random.default_rng(7)
    x = rng.normal(size=(9, 9))
    metric, target = x @ x.T + 0.1 * np.eye(9), rng.normal(size=9)
    rhs, norm = metric @ target, target @ metric @ target
    left, o, e, vectors, y, pivots = metric.copy(), rhs.copy(), norm, [], [], []
    for _ in range(5):
        p = int(np.argmax(np.diag(left)))
        v = left[:, p] / np.sqrt(left[p, p])
        f = o[p] / np.sqrt(left[p, p])
        left, o, e = left - np.outer(v, v), o - f * v, e - f * f
        vectors.append(v), y.append(f), pivots.append(p)
    lower = np.array([[vectors[n][p] for n in range(5)] for p in pivots])
    c = np.linalg.solve(lower.T, y)
    direct = np.linalg.solve(metric[np.ix_(pivots, pivots)], rhs[pivots])
    diff = target.copy()
    diff[pivots] -= direct
    check(
        np.allclose(np.triu(lower, 1), 0, atol=1e-12),
        "the pivot rows are lower triangular",
    )
    check(np.allclose(c, direct, rtol=1e-9), "coefficients equal the direct solve")
    check(
        abs(diff @ metric @ diff - e) < 1e-10 * norm, "residual norm = norm - sum y^2"
    )


if __name__ == "__main__":
    for claim in (claim1, claim2, claim3, claim4, claim5):
        claim()
    print(f"\n{len(FAILED)} failed")
    sys.exit(bool(FAILED))
