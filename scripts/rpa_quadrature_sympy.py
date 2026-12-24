#!/usr/bin/env python3
"""Imaginary-frequency quadratures of the RPA: the maps, their Jacobians, exactness.

Derivation: `book/src/18-rpa/02-quadratures.md`, sections
`{#quadratures-rule}` and `{#quadratures-elliptic}`.
Code: crates/ferric-rpa/src/quadrature.rs (build_quadrature, optimized_u0) and,
in crates/ferric-quadrature/src, frequency.rs (gauss_legendre_nodes,
chebyshev_tan_nodes), gauss_legendre.rs (gauss_legendre) and elliptic.rs
(EllipticRule::new, error_bound, agm, sc_and_slope). The functions below
transcribe those loops.

As coded, int_0^oo f(u) du ~ sum_k w_k f(u_k) with
  Gauss-Legendre: u = u0 (1 + x)/(1 - x),  w_k = w_k^GL 2 u0/(1 - x_k)^2
  MiniMax:        the Gauss-Legendre map at u0 = 0.3 (n <= 8), 0.4 (n <= 16),
                  0.5 (n > 16); the configured u0 is not read
  Chebyshev-Tan:  theta_k = pi k/(n + 1), x_k = cos theta_k,
                  u = u0 tan(pi (1 + x)/4),
                  w_k = pi/(n + 1) sin theta_k (u0 pi/4) sec^2(pi (1 + x_k)/4)
  Elliptic:       u = a sc(t|k'), k = a/b, t_j = (j - 1/2) K'/n,
                  w_j = a dn/cn^2 K'/n

Checks (each label carries "(claim Qn)"):
  Q1  du/dx of both maps symbolically: 2 u0/(1 - x)^2 and
      (u0 pi/4) sec^2(pi (1 + x)/4); both maps send (-1, 1) onto (0, oo)
      monotonically.
  Q2  Chebyshev-Tan is the trapezoid rule in theta: with x = cos theta,
      int_0^oo f du = int_0^pi f(u(cos theta)) u'(cos theta) sin theta dtheta,
      and the coded weight is the trapezoid step pi/(n + 1) times that
      Jacobian (symbolic identity, then numerically against the coded
      weights).
  Q3  Exactness anchor (Gauss-Legendre): an integrand whose pull-back
      f(u(x)) du/dx is x^m is integrated exactly for every m <= 2n - 1 (to a
      rounding bound derived from the sum), and not for m = 2n (negative
      control). This pins the nodes, the Newton/recurrence transcription and
      the Jacobian together. The nodes on (-1, 1) are the 40-digit ones
      rounded to double, the weights within 6 units of 2^-53 of theirs.
  Q4  Exactness anchor (Chebyshev-Tan): for f = u0/(u0^2 + u^2) the Jacobian
      cancels f, f u' = pi/4, so the rule equals
      (pi/4)(pi/(n + 1)) cot(pi/(2(n + 1))) at every n (rounding bound), and
      the error against the exact pi/2 falls as n^-2 for a Lorentzian of
      another scale (ratio within 3.5 to 4.5 per doubling).
  Q5  Independent route: closed-form integrals of RPA-shaped integrands with
      every scheme, against the exact values: int a/(a^2 + u^2) = pi/2, and
      the one-mode dRPA integrand
      (1/2pi) int [ln(1 + 2bD/(u^2 + D^2)) - 2bD/(u^2 + D^2)] du
        = (sqrt(D (D + 2b)) - D - b)/2;
      Gauss-Legendre and MiniMax at 48 nodes to the
      rounding bound of the sum, Chebyshev-Tan with error ratio 3.5 to 4.5 on
      each doubling n = 20 -> 40 -> 80.
  Q6  MiniMax is the Gauss-Legendre map with the tabulated u0, and the
      configured u0 does not change it; that table is 0.3/0.4/0.5 at the
      breakpoints 8 and 16 (Furche, JCP 122, 164106 (2005), as documented).
  Q7  Elliptic map: d sc/dt = dn/cn^2 (symbolic, from the derivatives of sn
      and cn); t -> K' - t sends u to ab/u; and the integrand
      g(t) = e a dn/(a^2 sn^2 + e^2 cn^2) has period 2K' and changes sign
      under t -> t + 2iK (30 digits, real and complex t).
  Q8  The relative error of the elliptic rule on int e/(u^2 + e^2) du is
      2 sum_l (-1)^l cos(2 pi n l y/K')/cosh(2 pi n l K/K') with
      e = a/dn(y|k') (30 digits), so at most eta = 4/(exp(2 pi n K/K') - 1),
      reached at e = a. The double-precision transcription of the code gives
      the same nodes and weights to 1e-9 relative.
  Q9  dRPA energies from random positive kernels: every excitation energy
      lies above the smallest orbital-energy difference, and the elliptic rule
      misses the plasmon value by at most 2 eta sum (B^P_ia)^2.
  Q10 The largest excitation energy is at most the largest orbital-energy
      difference times the square root of the largest eigenvalue of
      1 + Pi(0), with equality for equal differences. Twice the largest
      difference therefore holds it while that eigenvalue is at most 4.

Mutations (each turns the script red; exact one-occurrence substitutions):
  Gauss-Legendre weight drops the factor 2 of the Jacobian      (Q3 fails)
  Chebyshev-Tan weight uses sin^2 theta (no 1/sqrt(1-x^2))      (Q2, Q4 fail)
  Chebyshev-Tan Jacobian u0 pi/4 -> u0 pi/2                     (Q2, Q4 fail)
  optimized_u0 middle entry 0.4 -> 0.5                          (Q6 fails)
  Elliptic mirror weight dw (a/u)(b/u) -> dw (b/u)              (Q8 fails)
  error bound 4/(e^X - 1) -> 2/(e^X - 1)                        (Q8 fails)
  static Pi prefactor 4 -> 2                                    (Q10 fails)
Exits nonzero on any failed check; prints "FAIL <label>".
"""

import math
import sys

import mpmath as mp
import numpy as np
import sympy as sp

failures = []
EPS = np.finfo(float).eps


def check(label, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {label} {detail}")
    if not ok:
        failures.append(label)


# --- transcriptions of gauss_legendre.rs, frequency.rs and ferric-rpa's quadrature.rs


def legendre_and_deriv(n, x):
    p_prev, p = 1.0, x
    for k in range(2, n + 1):
        p_prev, p = p, ((2 * k - 1) * x * p - (k - 1) * p_prev) / k
    return p, n * (x * p - p_prev) / (x * x - 1.0)


def two_sum(a, b):
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


def two_prod(a, b):
    def split(v):
        c = 134217729.0 * v
        hi = c - (c - v)
        return hi, v - hi

    p = a * b
    (ah, al), (bh, bl) = split(a), split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def dd_add(a, b):
    s, e = two_sum(a[0], b[0])
    return two_sum(s, e + (a[1] + b[1]))


def dd_mul(a, b):
    p, e = two_prod(a[0], b[0])
    return two_sum(p, e + (a[0] * b[1] + a[1] * b[0]))


def dd_div(a, k):
    q = a[0] / k
    p, e = two_prod(q, k)
    return two_sum(q, ((a[0] - p) - e + a[1]) / k)


def legendre_pair(n, x):
    """P_n and P_{n-1} at x, all in double-double."""
    p_prev, p = (1.0, 0.0), x
    for k in range(2, n + 1):
        up = dd_mul(dd_mul(x, p), (float(2 * k - 1), 0.0))
        down = dd_mul(p_prev, (-float(k - 1), 0.0))
        p_prev, p = p, dd_div(dd_add(up, down), float(k))
    return p, p_prev


def one_minus_square(x):
    hi, lo = dd_mul(x, x)
    return dd_add((1.0, 0.0), (-hi, -lo))[0]


def root_and_weight(n, i):
    start = math.cos(math.pi * (4 * i + 3) / (4 * n + 2))
    for _ in range(100):
        p, dp = legendre_and_deriv(n, start)
        step = p / dp
        start -= step
        if abs(step) < 1e-15:
            break
    x = (start, 0.0)
    for _ in range(2):
        p, p_prev = legendre_pair(n, x)
        dp = n * (p_prev[0] - x[0] * p[0]) / one_minus_square(x)
        x = dd_add(x, (-p[0] / dp, 0.0))
    slope = n * legendre_pair(n, x)[1][0]
    return x[0], 2.0 * one_minus_square(x) / (slope * slope)


def gauss_legendre(n):
    x, w = np.zeros(n), np.zeros(n)
    for i in range(n // 2):
        node, weight = root_and_weight(n, i)
        x[i], x[n - 1 - i] = -node, node
        w[i], w[n - 1 - i] = weight, weight
    if n % 2 == 1:
        slope = n * legendre_pair(n, (0.0, 0.0))[1][0]
        w[n // 2] = 2.0 / (slope * slope)
    return x, w


def gauss_legendre_nodes(n, u0):
    x, w = gauss_legendre(n)
    freqs = u0 * (1.0 + x) / (1.0 - x)
    weights = w * 2.0 * u0 / (1.0 - x) ** 2
    return freqs, weights


def optimized_u0(n):
    if n <= 8:
        return 0.3
    if n <= 16:
        return 0.4
    return 0.5


def chebyshev_tan_nodes(n, u0):
    np1 = n + 1
    freqs, weights = [], []
    for k in range(1, n + 1):
        theta_k = math.pi * k / np1
        x_k = math.cos(theta_k)
        arg = math.pi * (1.0 + x_k) / 4.0
        omega_k = u0 * math.tan(arg)
        sec2 = 1.0 / math.cos(arg) ** 2
        w_k = (math.pi / np1) * math.sin(theta_k) * (u0 * math.pi / 4.0) * sec2
        freqs.append(omega_k)
        weights.append(w_k)
    return np.array(freqs), np.array(weights)


def build_quadrature(scheme, n, u0):
    if scheme == "gauss-legendre":
        return gauss_legendre_nodes(n, u0)
    if scheme == "minimax":
        return gauss_legendre_nodes(n, optimized_u0(n))
    if scheme == "chebyshev-tan":
        return chebyshev_tan_nodes(n, u0)
    raise ValueError(scheme)


# --- transcription of crates/ferric-quadrature/src/elliptic.rs ------------------


def agm(x, y):
    for _ in range(64):
        if abs(x - y) <= 1e-15 * abs(x):
            break
        x, y = 0.5 * (x + y), math.sqrt(x * y)
    return 0.5 * (x + y)


def elliptic_error_bound(n, a, b):
    k = a / b
    comp = math.sqrt((1.0 - k) * (1.0 + k))
    if comp == 0.0:
        return 0.0
    ratio = agm(1.0, k) / agm(1.0, comp)
    return 4.0 / math.expm1(2.0 * math.pi * n * ratio)


def sc_and_slope(u, k):
    a, c = [1.0], [math.sqrt((1.0 - k) * (1.0 + k))]
    b = k
    while c[-1] > 1e-16 * a[-1] and len(a) < 40:
        c.append(0.5 * (a[-1] - b))
        a.append(0.5 * (a[-1] + b))
        b = math.sqrt(a[-2] * b)
    steps = len(a) - 1
    phi = 2.0**steps * a[-1] * u
    for i in range(steps, 0, -1):
        phi = 0.5 * (phi + math.asin(c[i] / a[i] * math.sin(phi)))
    s, co = math.sin(phi), math.cos(phi)
    dn = math.sqrt(co * co + k * k * s * s)
    return s / co, dn / (co * co)


def elliptic_nodes(n, a, b):
    k = a / b
    step = 0.5 * math.pi / agm(1.0, k) / n
    nodes, weights = np.zeros(n), np.zeros(n)
    for i in range((n + 1) // 2):
        sc, slope = sc_and_slope((i + 0.5) * step, k)
        w, dw = a * sc, a * slope * step
        nodes[i], weights[i] = w, dw
        j = n - 1 - i
        if j != i:
            nodes[j] = a * (b / w)
            weights[j] = dw * (a / w) * (b / w)
    return nodes, weights


def rule(scheme, n, u0, f):
    u, w = build_quadrature(scheme, n, u0)
    vals = w * f(u)
    return vals.sum(), np.abs(vals).sum()


# --- checks ----------------------------------------------------------------------


def claim_q1():
    x, u0 = sp.symbols("x u0", positive=True)
    gl = u0 * (1 + x) / (1 - x)
    ct = u0 * sp.tan(sp.pi * (1 + x) / 4)
    d_gl = sp.simplify(sp.diff(gl, x) - 2 * u0 / (1 - x) ** 2) == 0
    d_ct = (
        sp.simplify(sp.diff(ct, x) - u0 * sp.pi / 4 / sp.cos(sp.pi * (1 + x) / 4) ** 2)
        == 0
    )
    ends = (
        sp.limit(gl, x, -1, "+") == 0
        and sp.limit(gl, x, 1, "-") == sp.oo
        and sp.limit(ct, x, -1, "+") == 0
        and sp.limit(ct, x, 1, "-") == sp.oo
    )
    check(
        "Q1 Jacobians du/dx of the GL and CT maps (claim Q1)",
        d_gl and d_ct and ends,
        f"GL {d_gl} CT {d_ct} endpoints {ends}",
    )


def claim_q2():
    th, u0 = sp.symbols("theta u0", positive=True)
    xx = sp.cos(th)
    jac_theta = sp.diff(u0 * sp.tan(sp.pi * (1 + xx) / 4), th)
    # dtheta-Jacobian is -(du/dx) sin(theta): the rule integrates over theta in (0, pi)
    target = -u0 * sp.pi / 4 / sp.cos(sp.pi * (1 + xx) / 4) ** 2 * sp.sin(th)
    sym = sp.simplify(jac_theta - target) == 0
    worst = 0.0
    for n in (1, 5, 20):
        for u0v in (0.2, 0.5):
            _, w = chebyshev_tan_nodes(n, u0v)
            for k in range(1, n + 1):
                t = math.pi * k / (n + 1)
                jac = -float(target.subs({th: t, u0: u0v}))
                worst = max(worst, abs(w[k - 1] - math.pi / (n + 1) * jac) / jac)
    check(
        "Q2 CT weight = trapezoid step x d u/d theta (claim Q2)",
        sym and worst < 1e-13,
        f"symbolic {sym}, worst relative weight error {worst:.1e}",
    )


def claim_q3():
    n, u0 = 6, 0.5
    worst, miss = 0.0, None
    for m in range(0, 2 * n + 1):

        def f(u, m=m):
            x = (u - u0) / (u + u0)
            return x**m * 2.0 * u0 / (u + u0) ** 2

        got, scale = rule("gauss-legendre", n, u0, f)
        exact = (1 - (-1) ** (m + 1)) / (m + 1)
        err = abs(got - exact)
        tol = 10 * n * EPS * max(scale, 1.0)
        if m <= 2 * n - 1:
            worst = max(worst, err / tol)
        else:
            miss = err
    check(
        "Q3 GL integrates pull-back x^m exactly for m <= 2n-1 (claim Q3)",
        worst < 1.0 and miss is not None and miss > 1e-6,
        f"worst err/bound {worst:.2f}; m = 2n error {miss:.1e} (must miss)",
    )
    rounded, worst_w = True, 0.0
    with mp.workdps(40):
        for n in (2, 3, 8, 20, 33, 48):
            x, w = gauss_legendre(n)
            for xi, wi in zip(x, w):
                root = mp.findroot(lambda t, n=n: mp.legendre(n, t), mp.mpf(xi))
                rounded &= abs(root) < 1e-30 if xi == 0.0 else float(root) == xi
                exact = 2 * (1 - root**2) / (n * mp.legendre(n - 1, root)) ** 2
                worst_w = max(worst_w, float(abs(wi - exact) / exact) * 2.0**53)
    check(
        "Q3 GL nodes are correctly rounded, weights to 6 units (claim Q3)",
        rounded and worst_w < 6.0,
        f"nodes rounded: {rounded}; worst weight {worst_w:.1f} units of 2^-53",
    )


def claim_q4():
    worst = 0.0
    for u0 in (0.2, 0.5, 1.3):
        for n in (1, 4, 14, 20, 64):
            got, scale = rule(
                "chebyshev-tan", n, u0, lambda u, u0=u0: u0 / (u0 * u0 + u * u)
            )
            exact = (
                (math.pi / 4) * (math.pi / (n + 1)) / math.tan(math.pi / (2 * (n + 1)))
            )
            worst = max(worst, abs(got - exact) / (10 * n * EPS * scale))
    ratios = []
    for a in (0.3, 3.0):

        def err(n, a=a):
            got, _ = rule("chebyshev-tan", n, 0.5, lambda u: a / (a * a + u * u))
            return abs(got - math.pi / 2)

        e20, e40, e80 = err(20), err(40), err(80)
        ratios += [e20 / e40, e40 / e80]
    order2 = all(3.5 < r < 4.5 for r in ratios)
    check(
        "Q4 CT Lorentzian closed form and n^-2 error (claim Q4)",
        worst < 1.0 and order2,
        f"worst err/bound {worst:.2f}; doubling ratios {[round(r, 2) for r in ratios]}",
    )


def claim_q5():
    d, b = 0.7, 0.35
    exact_mode = 0.5 * (math.sqrt(d * (d + 2 * b)) - d - b)

    def mode(u):
        g = 2 * b * d / (u * u + d * d)
        return (np.log1p(g) - g) / (2 * math.pi)

    def lor(u):
        return 0.8 / (0.64 + u * u)

    tests = ((lor, math.pi / 2), (mode, exact_mode))
    # Gauss-Legendre and MiniMax (u0 = 0.5 above 16 nodes) at the exact-dRPA
    # order 48: the mapped rule has converged to rounding, so the bound is the
    # rounding bound of the sum.
    worst = 0.0
    for scheme in ("gauss-legendre", "minimax"):
        for f, exact in tests:
            got, scale = rule(scheme, 48, 0.5, f)
            worst = max(worst, abs(got - exact) / (10 * 48 * EPS * max(scale, 1.0)))
    # Chebyshev-Tan converges as n^-2 on both integrands.
    ratios = []
    for f, exact in tests:
        e = [abs(rule("chebyshev-tan", n, 0.5, f)[0] - exact) for n in (20, 40, 80)]
        ratios += [e[0] / e[1], e[1] / e[2]]
    order2 = all(3.5 < r < 4.5 for r in ratios)
    check(
        "Q5 closed-form RPA integrands with every scheme (claim Q5)",
        worst < 1.0 and order2,
        f"GL/MM48 worst err/bound {worst:.2f}; CT ratios {[round(r, 2) for r in ratios]}",
    )


def claim_q6():
    same = all(
        np.array_equal(
            build_quadrature("minimax", n, 9.9)[1], gauss_legendre_nodes(n, expect)[1]
        )
        for n, expect in ((4, 0.3), (8, 0.3), (9, 0.4), (16, 0.4), (17, 0.5), (40, 0.5))
    )
    ignores = np.array_equal(
        build_quadrature("minimax", 12, 0.1)[0], build_quadrature("minimax", 12, 3.0)[0]
    )
    check(
        "Q6 MiniMax = GL at the tabulated u0, configured u0 unread (claim Q6)",
        same and ignores,
        f"table {same} ignores u0 {ignores}",
    )


def jacobi(t, m):
    return tuple(mp.ellipfun(name, t, m=m) for name in ("sn", "cn", "dn"))


def claim_q7():
    s, c, d = sp.symbols("sn cn dn", positive=True)
    # sn' = cn dn, cn' = -sn dn; the quotient rule and sn^2 + cn^2 = 1.
    slope = (c * d * c + s * s * d) / c**2
    sym = sp.simplify(slope.subs(s, sp.sqrt(1 - c**2)) - d / c**2) == 0
    worst = mp.mpf(0)
    with mp.workdps(30):
        for ratio in (5, 300):
            a, b = mp.mpf("0.4"), mp.mpf("0.4") * ratio
            k = a / b
            m1 = 1 - k * k
            kp, kk = mp.ellipk(m1), mp.ellipk(k * k)

            def sc(t, m1=m1):
                sn, cn, _ = jacobi(t, m1)
                return sn / cn

            def g(t, e, a=a, m1=m1):
                sn, cn, dn = jacobi(t, m1)
                return e * a * dn / (a**2 * sn**2 + e**2 * cn**2)

            for t in (0.21 * kp, 0.77 * kp):
                mirror = a * sc(kp - t) * a * sc(t) / (a * b) - 1
                worst = max(worst, abs(mirror))
                for z in (t, t + mp.mpc(0, 0.3) * kk):
                    for e in (a, 2 * a, b):
                        v = g(z, e)
                        worst = max(worst, abs(g(z + 2 * kp, e) / v - 1))
                        worst = max(worst, abs(g(z + mp.mpc(0, 2) * kk, e) / v + 1))
    check(
        "Q7 elliptic map: Jacobian, mirror image, periods (claim Q7)",
        sym and worst < 1e-20,
        f"symbolic {sym}, worst {mp.nstr(worst, 2)}",
    )


def claim_q8():
    formula, over, reach, code = mp.mpf(0), mp.mpf(0), mp.inf, 0.0
    with mp.workdps(30):
        for ratio, n in ((5, 2), (30, 5), (30, 6), (1000, 10), (10000, 20)):
            a, b = 0.3, 0.3 * ratio
            k = mp.mpf(a) / mp.mpf(b)
            m1 = 1 - k * k
            kp, kk = mp.ellipk(m1), mp.ellipk(k * k)
            eta = mp.mpf(elliptic_error_bound(n, a, b))
            grid = []
            for j in range(n):
                sn, cn, dn = jacobi((j + mp.mpf(1) / 2) * kp / n, m1)
                grid.append((a * sn / cn, a * dn / cn**2 * kp / n))
            u, w = elliptic_nodes(n, a, b)
            for j, (uj, wj) in enumerate(grid):
                code = max(code, abs(u[j] / uj - 1), abs(w[j] / wj - 1))
            for i in range(9):
                y = kp * i / 8
                e = a / jacobi(y, m1)[2]
                got = 2 / mp.pi * sum(wj * e / (uj**2 + e**2) for uj, wj in grid) - 1
                series = 2 * sum(
                    (-1) ** m
                    * mp.cos(2 * mp.pi * n * m * y / kp)
                    / mp.cosh(2 * mp.pi * n * m * kk / kp)
                    for m in range(1, 60)
                )
                formula = max(formula, abs(got - series))
                over = max(over, abs(got) / eta)
                if i == 0:
                    reach = min(reach, abs(got) / eta)
    check(
        "Q8 elliptic rule error formula and bound (claim Q8)",
        formula < 1e-20 and over < 1 + 1e-9 and reach > 0.7 and code < 1e-9,
        f"formula {mp.nstr(formula, 2)}, error/bound max {mp.nstr(over, 4)}, "
        f"at e = a min {mp.nstr(reach, 4)}, code nodes {float(code):.1e}",
    )


def claim_q9():
    rng = np.random.default_rng(5)
    worst, below, above = 0.0, np.inf, 0.0
    for spread in (3.0, 40.0, 400.0):
        d = np.sort(0.3 * spread ** rng.random(24))
        b_mat = 0.12 * rng.standard_normal((10, d.size)) * np.sqrt(d / d.max())
        half = np.sqrt(d)
        m = np.diag(d**2) + 4 * half[:, None] * (b_mat.T @ b_mat) * half
        omega = np.sqrt(np.linalg.eigvalsh(m))
        t1 = (b_mat**2).sum()
        exact = 0.5 * (omega - d).sum() - t1
        lo, hi = d.min(), 2.0 * d.max()
        below, above = min(below, omega.min() / lo), max(above, omega.max() / hi)
        for n in (3, 5, 8):
            got = 0.0
            for u, w in zip(*elliptic_nodes(n, lo, hi)):
                pi_mat = (b_mat * (4 * d / (u * u + d * d))) @ b_mat.T
                lam = np.linalg.eigvalsh(pi_mat)
                got += w * (np.log1p(lam) - lam).sum() / (2 * math.pi)
            limit = 2 * elliptic_error_bound(n, lo, hi) * t1
            worst = max(worst, abs(got - exact) / limit)
    check(
        "Q9 dRPA energies stay inside 2 eta sum B^2 (claim Q9)",
        1e-3 < worst <= 1.0 and below >= 1.0 and above <= 1.0,
        f"worst error/bound {worst:.2f}; excitation energies {below:.3f} x lower end, "
        f"{above:.3f} x upper end",
    )


def claim_q10():
    rng = np.random.default_rng(6)
    ratio, equal = 0.0, 0.0
    for spread in (1.0, 3.0, 40.0, 400.0):
        for strength in (0.05, 0.5, 3.0):
            d = np.sort(0.3 * spread ** rng.random(24))
            b_mat = strength * rng.standard_normal((10, d.size))
            half = np.sqrt(d)
            m = np.diag(d**2) + 4 * half[:, None] * (b_mat.T @ b_mat) * half
            top = math.sqrt(np.linalg.eigvalsh(m)[-1])
            eps0 = np.eye(10) + (b_mat * (4.0 / d)) @ b_mat.T
            limit = d.max() * math.sqrt(np.linalg.eigvalsh(eps0)[-1])
            ratio = max(ratio, top / limit)
            if spread == 1.0:
                equal = max(equal, abs(top / limit - 1))
    check(
        "Q10 the largest excitation energy against the static screening (claim Q10)",
        ratio <= 1 + 1e-12 and equal < 1e-12,
        f"largest ratio {ratio:.4f}, equal differences off by {equal:.1e}",
    )


def main():
    claim_q1()
    claim_q2()
    claim_q3()
    claim_q4()
    claim_q5()
    claim_q6()
    claim_q7()
    claim_q8()
    claim_q9()
    claim_q10()
    if failures:
        print(f"{len(failures)} check(s) failed")
        sys.exit(1)
    print("all quadrature identities verified")


if __name__ == "__main__":
    main()
