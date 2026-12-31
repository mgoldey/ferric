#!/usr/bin/env python3
"""Sympy/numpy checks of the robust local fit with one penalized fit per occupied.

Book: `book/src/13-local-mp2/08-robust-local-fit.md#lmp2-robust-local-fit`.

Conventions. V is the metric (P|Q), B_i the integrals (P|ia) of occupied i, one
column per virtual. s is the switch s(t) = t^3 (10 - 15 t + 6 t^2) of the distance
of a function's atom from the centre of i, 0 inside the window and 1 outside,
u = s^2, g = sqrt(1 - u). V_0 is V with every element between different shells
removed. The fit, the residual and the integrals are
    c_i = g (g V g + u V_0)^-1 g B_i,   R_i = B_i - V c_i,
    J_ij = c_i^T B_j + B_i^T c_j - c_i^T V c_j,   J_ij(global) = B_i^T V^-1 B_j.

Checks (each prints "FAIL [<name>]" when it fails; exit status nonzero):
  1 [penalty]      sympy: the scaled equations solve (V + u/(1-u) V_0) c = B, the
                   stationary point of (rho - c|rho - c) + u/(1-u) c^T V_0 c, and give
                   c = 0 at u = 1.
  2 [second-order] sympy, any c_i and c_j: J(global) - J = d_i^T V d_j with
                   d = V^-1 B - c. Numeric: halving d divides the error by 4.
  3 [panel]        J_ij = c_i^T B_j + R_i^T c_j; R_i is 0 on the functions with
                   u = 0 and u/(1-u) V_0 c_i on the others inside the window. With
                   Phi = u/(1-u) V_0 the same is c_i^T (B_j + Phi c_j) on D_i
                   plus R_i^T c_j on D_j outside D_i. For i = j it is
                   c^T V c + 2 c^T Phi c, positive semidefinite.
  4 [own-domain]   the error of J_ii is at most that of a sharp fit in the functions
                   with u = 0: the difference of the two error matrices is positive
                   semidefinite.
  5 [smooth]       sympy: a function that leaves enters J as an analytic function of
                   1 - u, and 1 - u starts as 20 (1-t)^3: the first and second
                   derivatives by t vanish there, the third is -120 times the
                   value. At the inner end u starts as 100 t^6.
  6 [global]       u = 0 on every function gives B_i^T V^-1 B_j.
  7 [condition]    scaled to V_0 = 1, the eigenvalues of the fit matrix lie between
                   the smallest and the largest of V. Two equal functions, one of
                   them fading, share one coefficient and J does not change.
  8 [rotation]     cartesian d functions turned by a general matrix: J does not
                   change with V_0, and changes with the plain diagonal of V.
  9 [bound]        with the largest column norm over each shell S of D_i of c_i, c_j
                   and B_j, and of R_i outside D_i: |J_ij| is at most the sum over S of
                   |c_i| (|B_j| + |Phi| |c_j|), and of |R_i| |c_j| outside D_i.

Mutations (each turns the named check red):
  - the penalty matrix acts without the factor u          [penalty]
  - the last term of J has the factor 1/2                 [second-order]
  - the residual is taken as zero in the window           [panel]
  - the sharp fit gets the functions of the window too    [own-domain]
  - the penalty is u = s in place of s^2                  [smooth]
  - the fit matrix has no penalty                       [condition]
  - the shell blocks are replaced by the diagonal         [rotation]
  - the bound leaves out the residual                     [bound]

Run: OPENBLAS_NUM_THREADS=1 python3 scripts/lmp2_robust_local_fit_sympy.py
"""

import sys

import numpy as np
import sympy as sp

FAILED = []


def check(name, ok, note=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {note}")
    if not ok:
        FAILED.append(name)


def switch(t):
    return t**3 * (10 - 15 * t + 6 * t**2)


def penalty(s):
    return s**2


def blocks(v, shells):
    """V without the elements between different shells"""
    same = shells[:, None] == shells[None, :]
    return np.where(same, v, 0.0)


def fit(v, b, u, shells):
    """c of one occupied, full length; the functions with u = 1 get 0"""
    p = np.flatnonzero(u < 1)
    g = np.sqrt(1 - u[p])
    w = np.sqrt(u[p])
    a = g[:, None] * v[np.ix_(p, p)] * g
    a += w[:, None] * blocks(v, shells)[np.ix_(p, p)] * w
    c = np.zeros_like(b)
    c[p] = g[:, None] * np.linalg.solve(a, g[:, None] * b[p])
    return c


def robust(v, bi, bj, ci, cj):
    last = ci.T @ v @ cj
    return ci.T @ bj + bi.T @ cj - last


def symbolic():
    u, v, w, x = sp.symbols("u v w x", positive=True)
    b1, b2 = sp.symbols("b1 b2")
    metric = sp.Matrix([[v, x], [x, w]])
    b = sp.Matrix([b1, b2])
    # function 1 whole, function 2 with the penalty
    g = sp.diag(1, sp.sqrt(1 - u))
    scaled = g * metric * g + sp.diag(0, u * w)
    c = g * scaled.LUsolve(g * b)
    y1, y2 = sp.symbols("y1 y2")
    y = sp.Matrix([y1, y2])
    phi = u / (1 - u)
    goal = (y.T * metric * y - 2 * y.T * b)[0] + phi * w * y2**2
    at = {y1: c[0], y2: c[1]}
    ok = all(sp.simplify(sp.diff(goal, q).subs(at)) == 0 for q in (y1, y2))
    ok &= sp.simplify(c[1].subs(u, 1)) == 0
    check("penalty", ok, "stationary, and c = 0 at u = 1")

    ci, cj = sp.Matrix(sp.symbols("p1 p2")), sp.Matrix(sp.symbols("q1 q2"))
    bj = sp.Matrix(sp.symbols("e1 e2"))
    inv = metric.inv()
    j = (ci.T * bj + b.T * cj - ci.T * metric * cj)[0]
    di, dj = inv * b - ci, inv * bj - cj
    gap = (b.T * inv * bj)[0] - j - (di.T * metric * dj)[0]
    exact = sp.simplify(gap) == 0

    rng = np.random.default_rng(3)
    vn, sh = model(rng)
    bi, bk = rng.normal(size=(2, len(vn), 4))
    best = [np.linalg.solve(vn, q) for q in (bi, bk)]
    off = rng.normal(size=(2, len(vn), 4))
    errs = []
    for h in (1e-2, 5e-3):
        moved = [q + h * d for q, d in zip(best, off)]
        e = robust(vn, bi, bk, *moved) - bi.T @ best[1]
        errs.append(np.abs(e).max())
    ok = exact and abs(errs[0] / errs[1] - 4) < 1e-6
    check(
        "second-order", ok, f"halving the fit error divides by {errs[0] / errs[1]:.6f}"
    )

    # function 2 leaves: J from the block elimination of function 1
    t = sp.symbols("t")
    schur = w - x**2 / v
    rest = b2 - x * b1 / v
    part = sp.Matrix([[c[0]], [c[1]]])
    j_ii = (2 * part.T * b - part.T * metric * part)[0]
    om = sp.symbols("omega", positive=True)
    left = sp.simplify(j_ii.subs(u, 1 - om) - b1**2 / v)
    den = om * schur + (1 - om) * w
    # J_ii = c^T V c + 2 c^T Phi c, in closed form
    want = rest**2 * om * (om * schur + 2 * (1 - om) * w) / den**2
    analytic = sp.simplify(left - want) == 0 and sp.simplify(den.subs(om, 0) - w) == 0
    gone = 1 - penalty(switch(t))
    outer = [sp.diff(gone, t, k).subs(t, 1) for k in range(4)]
    low = sp.Poly(sp.expand(penalty(switch(t))), t).monoms()[-1][0]
    lead = sp.Poly(sp.expand(penalty(switch(t))), t).coeff_monomial(t**6)
    ok = analytic and outer == [0, 0, 0, -120] and (low, lead) == (6, 100)
    check(
        "smooth", ok, f"derivatives of 1-u at the outer end {outer}, u ~ t^{low} inside"
    )


def model(rng, n=12):
    """a metric of shells of 1 and 3 functions that decays with their distance"""
    shells = np.repeat(np.arange(n // 2), [1, 3] * (n // 4))
    n = len(shells)
    x = rng.normal(size=(n, n))
    d = np.abs(shells[:, None] - shells[None])
    v = (x @ x.T / n + np.eye(n)) * np.exp(-0.3 * d**2)
    return (v + v.T) / 2 + 0.2 * np.eye(n), shells


def numeric():
    rng = np.random.default_rng(7)
    v, sh = model(rng)
    n = len(v)
    bi, bj = rng.normal(size=(2, n, 5))
    ns = sh.max() + 1
    # occupied i sits at shell 0 and j at the other end
    far = np.arange(ns)
    ti = np.clip((far - 1.5) / 2.6, 0, 1)[sh]
    tj = np.clip((far[::-1] - 1.5) / 2.6, 0, 1)[sh]
    ui, uj = penalty(switch(ti)), penalty(switch(tj))
    assert (ui == 0).any() and ((ui > 0) & (ui < 1)).any() and (ui == 1).any()
    ci, cj = fit(v, bi, ui, sh), fit(v, bj, uj, sh)
    j = robust(v, bi, bj, ci, cj)

    ri = bi - v @ ci
    inner, win = ui == 0, (ui > 0) & (ui < 1)
    ri[inner] = 0
    phi = np.where(win, ui / np.where(win, 1 - ui, 1), 0)
    root = np.sqrt(phi)[:, None]
    pen = root * blocks(v, sh) * root.T
    off = np.abs(ci.T @ bj + ri.T @ cj - j).max()
    off = max(off, np.abs(ri[win] - (pen @ ci)[win]).max())
    own, rest = ui < 1, (ui == 1) & (uj < 1)
    one = ci[own].T @ (bj + pen @ cj)[own] + ri[rest].T @ cj[rest]
    off = max(off, np.abs(one - j).max())
    jii = robust(v, bi, bi, ci, ci)
    off = max(off, np.abs(ci.T @ v @ ci + 2 * ci.T @ pen @ ci - jii).max())
    low = np.linalg.eigvalsh(jii).min()
    check("panel", off < 1e-12 and low > -1e-12, f"deviation {off:.1e}")

    exact = bi.T @ np.linalg.solve(v, bi)
    p = np.flatnonzero(ui == 0)
    sharp = bi[p].T @ np.linalg.solve(v[np.ix_(p, p)], bi[p])
    low = np.linalg.eigvalsh((exact - sharp) - (exact - jii)).min()
    gain = np.trace(exact - jii) / np.trace(exact - sharp)
    check(
        "own-domain",
        low > -1e-12 and gain < 0.99,
        f"smallest eigenvalue {low:.1e}, error ratio {gain:.2f}",
    )

    zero = np.zeros(n)
    every = robust(v, bi, bj, fit(v, bi, zero, sh), fit(v, bj, zero, sh))
    off = np.abs(every - bi.T @ np.linalg.solve(v, bj)).max()
    check("global", off < 1e-12, f"deviation {off:.1e}")

    ok = True
    for seed in range(20):
        r = np.random.default_rng(seed)
        m, k = model(r)
        d = np.sqrt(np.diag(m))
        k = np.arange(len(k))
        m = m / d / d[:, None]
        m = 0.999 * m + 0.001 * np.ones_like(m) if seed % 2 else m
        np.fill_diagonal(m, 1)
        u = r.uniform(size=len(k)) * (r.uniform(size=len(k)) > 0.3)
        g, w = np.sqrt(1 - u), np.sqrt(u)
        a = g[:, None] * m * g + w[:, None] * blocks(m, k) * w
        e, f = np.linalg.eigvalsh(a), np.linalg.eigvalsh(m)
        ok &= e[0] > f[0] - 1e-13 and e[-1] < f[-1] + 1e-13
    # function n is a copy of function 0 and fades
    c = np.r_[np.arange(n), 0]
    vv, bb = v[np.ix_(c, c)], bi[c]
    one = np.arange(n + 1)
    twin = []
    for fade in (0.3, 0.9, 1.0):
        q = fit(vv, bb, np.r_[zero, fade], one)
        twin.append(np.abs(robust(vv, bb, bb, q, q) - exact).max())
    ok &= max(twin) < 1e-11
    check("condition", ok, f"a doubled function moves J by {max(twin):.1e}")

    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    mix = np.eye(n)
    first = np.flatnonzero(sh == 3)
    mix[np.ix_(first, first)] = q @ np.diag([1.0, 1.7, 0.6])
    turned = mix @ v @ mix.T
    cc = [fit(turned, mix @ b, u_, sh) for b, u_ in ((bi, ui), (bj, uj))]
    off = np.abs(robust(turned, mix @ bi, mix @ bj, *cc) - j).max()
    each = np.arange(n)
    dd = [fit(turned, mix @ b, u_, each) for b, u_ in ((bi, ui), (bj, uj))]
    ee = [fit(v, b, u_, each) for b, u_ in ((bi, ui), (bj, uj))]
    bad = robust(turned, mix @ bi, mix @ bj, *dd) - robust(v, bi, bj, *ee)
    ok = off < 1e-12 and np.abs(bad).max() > 1e-4
    check(
        "rotation",
        ok,
        f"shell blocks {off:.1e}, plain diagonal {np.abs(bad).max():.1e}",
    )


def bound():
    """the shell-wise bound of J, for integrals anywhere and for those of j far from i"""
    worst, ok = 0.0, True
    for seed in range(40):
        rng = np.random.default_rng(seed)
        v, sh = model(rng)
        far = np.arange(sh.max() + 1)
        ti = np.clip((far - 1.5) / 2.6, 0, 1)[sh]
        tj = np.clip((far[::-1] - 1.5) / 2.6, 0, 1)[sh]
        ui, uj = penalty(switch(ti)), penalty(switch(tj))
        bi, bj = rng.normal(size=(2, len(v), 3))
        if seed % 2:
            bi[ui == 1] = 0
            bj[ui < 1] = 0
        ci, cj = fit(v, bi, ui, sh), fit(v, bj, uj, sh)
        ri = bi - v @ ci
        total = 0.0
        for k in far:
            p = sh == k
            nci, ncj, nbj, nri = (
                np.linalg.norm(x[p], axis=0).max() for x in (ci, cj, bj, ri)
            )
            u = ui[p][0]
            if u < 1:
                phi = u / (1 - u) * np.linalg.norm(v[np.ix_(p, p)])
                total += nci * (nbj + phi * ncj)
            else:
                total += nri * ncj
        most = np.abs(robust(v, bi, bj, ci, cj)).max()
        ok &= most <= total * (1 + 1e-12)
        worst = max(worst, most / total)
    check("bound", ok and worst > 0.1, f"largest |J| / bound {worst:.2f}")


symbolic()
numeric()
bound()
if FAILED:
    sys.exit(f"failed: {FAILED}")
print("all checks passed")
