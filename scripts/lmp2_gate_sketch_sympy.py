#!/usr/bin/env python3
"""Sympy/numpy checks of the estimated norms that select integrals of the occupied gate.

Book: `book/src/13-local-mp2/09-gate-sketch.md#lmp2-gate-sketch`.

Conventions. J_kj is the block (ka|jb) of the robust local fit (a rows, b columns),
    J_kj = c_k^T (B_j + Phi_k c_j) on D_k + R_k^T c_j on D_j outside D_k,
and W_k = Phi_k c_k on the window of k, R_k outside D_k, 0 elsewhere. G has one row
per virtual and m = 8 columns of independent normal numbers. The estimate of the norm of
row a is |(J G)_a| / sqrt(m), and that of a column the same with J^T.

Checks (each prints "FAIL [<name>]" when it fails; exit status nonzero):
  1 [factors] J G and J^T G from products of c, B and W with G alone.
  2 [mean]    sympy: the square of the estimate has the mean n^2 and the variance
              2 n^4 / m, n the norm of the row.
  3 [miss]    sympy: the chance of an estimate below the cut t is
              1 - exp(-x)(1 + x + x^2/2 + x^3/6), x = 4 (t/n)^2, at most
              (32/3) (t/n)^8, which is 1.1e-12 at n = 42 t. Sampled at n = 2 t.
  4 [signs]   random signs in the place of G give a row of two equal elements the
              estimate 0 with the chance 2^-8.
  5 [cost]    sympy: 2 x (2x - y) + 2 y (2y - x), the share of (ia|jb) = x and
              (ib|ja) = y of the two orders of a pair, is between 2 and 6 times x^2 + y^2.
  6 [screen]  |sum_k F_ik J_kj + J_ik F_kj| <= |F| m + m |F|, m the largest elements.

Mutations (each turns the named check red):
  - the penalty in the window is left out of W             [factors]
  - the sum is divided by m + 1                            [mean]
  - G has 4 columns                                        [miss]
  - one of the two numbers is 2 in the place of 1          [signs]
  - the exchange integral has the other sign               [cost]
  - the bound has the first sum only                       [screen]

Run: OPENBLAS_NUM_THREADS=1 python3 scripts/lmp2_gate_sketch_sympy.py
"""

import itertools
import sys

import numpy as np
import sympy as sp

FAILED = []
COLUMNS = 8


def check(name, ok, note=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {note}")
    if not ok:
        FAILED.append(name)


def fit(v, b, u):
    """Coefficients and W of one occupied, every function a shell of its own."""
    g = np.sqrt(1 - u)
    d = np.diag(np.diag(v))
    c = g[:, None] * np.linalg.solve(g[:, None] * v * g + u * d, g[:, None] * b)
    w = b - v @ c
    w[u == 0] = 0
    return c, w


def factors():
    """The sketch of a pair from the products of each factor with G."""
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(20):
        x = rng.normal(size=(24, 24))
        v = x @ x.T / 24 + np.eye(24)
        uk, uj = np.zeros(24), np.zeros(24)
        uk[8:12], uk[12:] = rng.uniform(0.1, 0.9, 4), 1
        uj[10:14], uj[:10] = rng.uniform(0.1, 0.9, 4), 1
        bk, bj = rng.normal(size=(2, 24, 5))
        (ck, wk), (cj, _) = fit(v, bk, uk), fit(v, bj, uj)
        j = ck.T @ bj + bk.T @ cj - ck.T @ v @ cj
        g = rng.normal(size=(5, COLUMNS))
        window = (uk > 0) & (uk < 1)
        inside, outside = uk < 1, uk == 1
        phi = np.zeros(24)
        phi[window] = (uk / (1 - np.where(uk < 1, uk, 0)) * np.diag(v))[window]
        bz, cz = bj @ g, cj @ g
        rows = ck[inside].T @ (bz + phi[:, None] * cz)[inside]
        rows += wk[outside].T @ cz[outside]
        wz = wk @ g
        wz[window] = phi[window, None] * (ck @ g)[window]
        cols = bj.T @ (ck @ g) + cj.T @ wz
        worst = max(worst, abs(rows - j @ g).max(), abs(cols - j.T @ g).max())
    check("factors", worst < 1e-11, f"largest difference {worst:.1e}")


def mean():
    """Moments of the estimate, from those of normal numbers: 1 and 3."""
    a, b, m = sp.symbols("a b m", positive=True)
    # z = a g1 + b g2 of a row (a, b): E z^2 and E z^4, term by term
    moment = {0: 1, 1: 0, 2: 1, 3: 0, 4: 3}

    def expect(power):
        terms = (
            sp.binomial(power, i)
            * a**i
            * b ** (power - i)
            * moment[i]
            * moment[power - i]
            for i in range(power + 1)
        )
        return sp.expand(sum(terms))

    n2 = a**2 + b**2
    average = m * expect(2) / m
    variance = m * (expect(4) - expect(2) ** 2) / m**2
    ok = sp.simplify(average - n2) == 0 and sp.simplify(variance - 2 * n2**2 / m) == 0
    check("mean", ok, "mean n^2, variance 2 n^4 / m")


def miss():
    """The chance that a row of norm n has an estimate below t."""
    x, y, r = sp.symbols("x y r", positive=True)
    half = sp.Integer(COLUMNS) / 2
    # the sum of 8 squares of normal numbers, over 2, has this density
    chance = sp.integrate(y ** (half - 1) * sp.exp(-y) / sp.gamma(half), (y, 0, x))
    closed = 1 - sp.exp(-x) * (1 + x + x**2 / 2 + x**3 / 6)
    ok = sp.simplify(chance - closed) == 0
    # exp(-y) <= 1 in the integral
    top = sp.integrate(y ** (half - 1) / sp.gamma(half), (y, 0, x)).subs(x, 4 * r**2)
    ok &= sp.simplify(top - sp.Rational(32, 3) * r**8) == 0
    at = float(top.subs(r, sp.Rational(1, 42)))
    ok &= 1.0e-12 < at < 1.2e-12
    rng = np.random.default_rng(5)
    z = rng.normal(size=(200_000, COLUMNS))
    seen = np.mean(np.sqrt((z**2).mean(axis=1)) < 0.5)
    want = float(closed.subs(x, 1))
    ok &= abs(seen - want) < 4 * np.sqrt(want / 200_000)
    check(
        "miss", ok, f"{at:.1e} at n = 42 t; at n = 2 t {want:.4f}, sampled {seen:.4f}"
    )


def signs():
    """Every pair of rows of signs: those that cancel a row (1, 1)."""
    values = (-1.0, 1.0)
    zero = sum(a + b == 0 for a, b in itertools.product(values, repeat=2)) / 4
    check(
        "signs",
        zero**COLUMNS == 1 / 256,
        f"chance {zero**COLUMNS:.4f} of the estimate 0",
    )


def cost():
    """The quadratic form of two exchange partners in the energy of a pair."""
    x, y = sp.symbols("x y", real=True)
    energy = 2 * x * (2 * x - y) + 2 * y * (2 * y - x)
    levels = sorted((sp.hessian(energy, (x, y)) / 2).eigenvals())
    alone = sp.expand(energy - energy.subs(x, 0))
    ok = levels == [2, 6] and alone == 4 * x**2 - 4 * x * y
    check("cost", ok, f"eigenvalues {levels}")


def screen():
    """The largest elements bound the couplings."""
    rng = np.random.default_rng(7)
    ok, worst = True, 0.0
    for _ in range(50):
        no, nv = 5, 4
        f = rng.normal(size=(no, no))
        f = f + f.T
        np.fill_diagonal(f, 0)
        j = rng.normal(size=(no, no, nv, nv)) * 10.0 ** rng.uniform(
            -3, 0, (no, no, 1, 1)
        )
        n = np.einsum("ik,kjab->ijab", f, j) + np.einsum("ikab,kj->ijab", j, f)
        m = abs(j).max(axis=(2, 3))
        first, second = abs(f) @ m, m @ abs(f)
        ratio = abs(n).max(axis=(2, 3)) / (first + second)
        ok &= ratio.max() <= 1 + 1e-12
        worst = max(worst, ratio.max())
    check("screen", ok and worst > 0.5, f"largest |n| / bound {worst:.2f}")


factors()
mean()
miss()
signs()
cost()
screen()
if FAILED:
    sys.exit(f"failed: {FAILED}")
print("all checks passed")
