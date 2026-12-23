#!/usr/bin/env python3
"""The primitive screen of the 3-centre terf / terfc kernel is a bound.

Derivation: `book/src/04-operators/02-terf-table-engine.md`, section
"Primitive screening". Code: `md_terms::charge_norms`, `md_terms::eri3_values`
in crates/ferric-integrals/shim/shim.cc.

Statement. Let K be any kernel with 0 <= K(r) <= 1/r, and
  f(r) = S_P(r - P) exp(-p |r - P|^2),
  g(r) = S_A(r - A) S_B(r - B) exp(-a |r - A|^2 - b |r - B|^2),
where each S_X is homogeneous of degree l_X with |S_X(r)| <= |r|^l_X. Then
  |(f|K|g)| <= min( N(f) V(g), V(f) N(g) ),   V(h) = C N(h)^(2/3) M(h)^(1/3),
  C = (3/2) (4 pi / 3)^(1/3),
for any N(h) >= int |h| and M(h) >= sup |h|. With q = a + b, mu = a b / q,
Q = (a A + b B)/q and |g| <= exp(-mu |AB|^2) sum_k c_k rho^k exp(-q rho^2),
sum_k c_k x^k = (x + |QA|)^lA (x + |QB|)^lB, the code uses
  N = sum_k c_k 2 pi Gamma((k+3)/2) q^(-(k+3)/2),
  M = sum_k c_k (k / (2 e q))^(k/2).
No derivative of K appears, so no bound on one is needed.

Claims (each prints "ok [label]" or "FAIL [label]"):
  1 [kernel]     0 <= terf(r; r0, w) <= 1 for r >= 0 and every r0 >= 0, w > 0,
                 so terf/r and terfc/r both lie in [0, 1/r]: terf(0) = 0, it is
                 increasing, its limit is 1 (sympy).
  2 [bathtub]    of all h with 0 <= h <= M and int h = N, the ball maximises
                 int h/r, and the maximum is C N^(2/3) M^(1/3) (sympy for the
                 value; numerically for Gaussian-type profiles).
  3 [moments]    the radial moment and the supremum used for N and M (sympy).
  4 [harmonics]  libint2's real solid harmonics, in the normalisation its
                 cart->pure transform uses, obey sum_m S_lm^2 = r^(2l), so
                 |S_lm| <= r^l like the Cartesian monomials (exact, l <= 6).
  5 [ss-ratio]   for s functions on one centre the bound over the Coulomb value
                 is (C/2) sqrt(1 + min/max) in [1.209, 1.710] (sympy).
  6 [reference]  the McMurchie-Davidson values used as truth in claim 7 equal,
                 for Coulomb, a quadrature of
                 1/r = 2/sqrt(pi) int exp(-u^2 r^2) du with no Hermite step.
  7 [bound]      |value| <= bound on random contraction-free triples, l <= 4 on
                 every centre, exponents 0.02 .. 1e4, Coulomb, terf and terfc
                 (30-digit MD). Prints the worst and the median ratio.
  8 [total]      dropping every triple whose bound is below tau / n_triples
                 moves a contracted integral by at most tau.

Mutations (each turns the script red; recorded in
crates/ferric-python/tests/test_derivation_scripts.py):
  - the constant C divided by 4: FAIL [bathtub]
  - the shifts |QA|, |QB| dropped from the polynomial: FAIL [bound]
  - the harmonics scaled by sqrt(2) for m = 0 too: FAIL [harmonics]
  - terf written as the difference of the two erfs: FAIL [kernel]
  - the cut not divided by the number of triples: FAIL [total]

Run: python scripts/terf_primitive_screen_sympy.py
"""

import math
import random
import sys
from functools import lru_cache

import mpmath as mp
import sympy as sp

mp.mp.dps = 30
FAILED = []


def check(label, ok, note=""):
    print(f"{'ok' if ok else 'FAIL'} [{label}] {note}")
    if not ok:
        FAILED.append(label)


C_BATHTUB = 1.5 * (4.0 * math.pi / 3.0) ** (1.0 / 3.0)


# --------------------------------------------------------------------------
# The bound, as the C++ evaluates it (double precision)
# --------------------------------------------------------------------------
def charge_norms(c, q):
    """(N, V) of sum_k c_k rho^k exp(-q rho^2)."""
    n = m = 0.0
    mom = [(math.pi / q) ** 1.5, 2.0 * math.pi / q**2]
    for k, ck in enumerate(c):
        if k >= 2:
            mom.append(mom[k - 2] * (k + 1) / (2.0 * q))
        n += ck * mom[k]
        m += ck * ((k / (2.0 * math.e * q)) ** (k / 2.0) if k else 1.0)
    return n, C_BATHTUB * (n * n * m) ** (1.0 / 3.0)


def pair_poly(la, lb, qa, qb):
    c = [1.0]
    for shift, l in ((qa, la), (qb, lb)):
        for _ in range(l):
            nxt = [shift * x for x in c] + [0.0]  # x -> x + shift
            for k, x in enumerate(c):
                nxt[k + 1] += x
            c = nxt
    return c


def triple_bound(p, lp, a, la, b, lb, ab):
    q = a + b
    nf, vf = charge_norms([0.0] * lp + [1.0], p)
    ng, vg = charge_norms(pair_poly(la, lb, b / q * ab, a / q * ab), q)
    return math.exp(-a * b / q * ab * ab) * min(nf * vg, vf * ng)


# --------------------------------------------------------------------------
# 1 kernel
# --------------------------------------------------------------------------
r, r0, w = sp.symbols("r r_0 omega", positive=True)
terf = (sp.erf(w * (r - r0)) + sp.erf(w * (r + r0))) / 2
slope = (
    w
    / sp.sqrt(sp.pi)
    * (sp.exp(-(w**2) * (r - r0) ** 2) + sp.exp(-(w**2) * (r + r0) ** 2))
)
check(
    "kernel",
    sp.simplify(terf.subs(r, 0)) == 0
    and sp.simplify(sp.diff(terf, r) - slope) == 0
    and slope.is_positive
    and sp.limit(terf.subs({r0: 2, w: 3}), r, sp.oo) == 1,
    "terf(0) = 0, d terf/dr > 0, terf -> 1: terf and terfc lie in [0, 1]",
)

# --------------------------------------------------------------------------
# 2 bathtub: int h (1/r - 1/R) <= M int_{r<R} (1/r - 1/R), since the bracket is
# positive exactly inside the ball; with (4 pi/3) R^3 M = N the 1/R terms cancel
# --------------------------------------------------------------------------
N, M, R = sp.symbols("N M R", positive=True)
ball = sp.integrate(4 * sp.pi * r**2 * M / r, (r, 0, R))
val = ball.subs(R, (3 * N / (4 * sp.pi * M)) ** sp.Rational(1, 3))
const = sp.Rational(3, 2) * (4 * sp.pi / 3) ** sp.Rational(1, 3)
exact_c = (
    sp.simplify(val / (N ** sp.Rational(2, 3) * M ** sp.Rational(1, 3)) - const) == 0
)
worst = 0.0
for k in range(13):
    for q in (0.02, 1.0, 300.0):
        n = float(
            2
            * mp.pi
            * mp.gamma((k + 3) / mp.mpf(2))
            * mp.mpf(q) ** (-(k + 3) / mp.mpf(2))
        )
        v0 = float(
            2
            * mp.pi
            * mp.gamma((k + 2) / mp.mpf(2))
            * mp.mpf(q) ** (-(k + 2) / mp.mpf(2))
        )
        m = (k / (2 * math.e * q)) ** (k / 2) if k else 1.0
        worst = max(worst, v0 / (C_BATHTUB * n ** (2 / 3) * m ** (1 / 3)))
check(
    "bathtub",
    exact_c and abs(float(const) - C_BATHTUB) < 1e-12 and 0.5 < worst <= 1.0,
    f"C = {C_BATHTUB:.6f}; potential at the origin / bound <= {worst:.3f}",
)

# --------------------------------------------------------------------------
# 3 moments
# --------------------------------------------------------------------------
qs = sp.symbols("q", positive=True)
ok = True
for k in range(9):
    mom = sp.integrate(4 * sp.pi * r ** (k + 2) * sp.exp(-qs * r**2), (r, 0, sp.oo))
    ok &= (
        sp.simplify(
            mom
            - 2
            * sp.pi
            * sp.gamma(sp.Rational(k + 3, 2))
            * qs ** (-sp.Rational(k + 3, 2))
        )
        == 0
    )
    if k:
        h = r**k * sp.exp(-qs * r**2)
        rs = sp.sqrt(k / (2 * qs))
        ok &= sp.simplify(sp.diff(h, r).subs(r, rs)) == 0
        ok &= (
            sp.simplify(h.subs(r, rs) / (k / (2 * sp.E * qs)) ** sp.Rational(k, 2) - 1)
            == 0
        )
for k, ck in ((0, 1.0), (1, 1.0), (4, 1.0), (7, 1.0)):
    n, _ = charge_norms([0.0] * k + [ck], 0.7)
    ok &= (
        abs(
            n / float(2 * mp.pi * mp.gamma((k + 3) / 2) * mp.mpf(0.7) ** (-(k + 3) / 2))
            - 1
        )
        < 1e-13
    )
check(
    "moments",
    bool(ok),
    "int rho^k e^{-q rho^2}, sup rho^k e^{-q rho^2}; recurrence = Gamma form",
)

# --------------------------------------------------------------------------
# 4 harmonics: a port of libint2::solidharmonics coeff(l, m, lx, ly, lz)
# --------------------------------------------------------------------------
fac = sp.factorial


def df(n):  # (n-1)!! as libint2's df_Kminus1
    return sp.factorial2(n - 1) if n > 0 else sp.Integer(1)


def parity(i):
    return -1 if i % 2 else 1


@lru_cache(None)
def sh_coeff(l, m, lx, ly, lz):
    am = abs(m)
    if (lx + ly - am) % 2 or lx + ly < am:
        return sp.Integer(0)
    j = (lx + ly - am) // 2
    i = am - lx
    if (1 if m >= 0 else -1) != parity(abs(i)):
        return sp.Integer(0)
    pf = (
        sp.sqrt(
            fac(2 * lx)
            * fac(2 * ly)
            * fac(2 * lz)
            * fac(l - am)
            / (fac(2 * l) * fac(l) * fac(l + am) * fac(lx) * fac(ly) * fac(lz))
        )
        / 2**l
    )
    pf *= parity(int((i - 1) / 2)) if m < 0 else parity(int(i / 2))
    tot = sp.Integer(0)
    for ii in range(j, (l - am) // 2 + 1):
        s1 = sp.Integer(0)
        for k in range(max((lx - am) // 2, 0), min(j, lx // 2) + 1):
            if 0 <= lx - 2 * k <= am:
                s1 += sp.binomial(j, k) * sp.binomial(am, lx - 2 * k) * parity(k)
        tot += (
            sp.binomial(l, ii)
            * sp.binomial(ii, j)
            * parity(ii)
            * fac(2 * (l - ii))
            / fac(l - am - 2 * ii)
            * s1
        )
    tot *= sp.sqrt(df(2 * l) / (df(2 * lx) * df(2 * ly) * df(2 * lz)))
    m_scale = 1 if m == 0 else sp.sqrt(2)
    return sp.nsimplify(m_scale * pf * tot)


def carts(l):
    return [(i, j, l - i - j) for i in range(l, -1, -1) for j in range(l - i, -1, -1)]


x, y, z = sp.symbols("x y z", real=True)
ok = True
for l in range(7):
    tot = sp.Integer(0)
    for m in range(-l, l + 1):
        tot += (
            sum(
                sh_coeff(l, m, *c) * x ** c[0] * y ** c[1] * z ** c[2] for c in carts(l)
            )
            ** 2
        )
    ok &= sp.expand(sp.expand(tot) - sp.expand((x**2 + y**2 + z**2) ** l)) == 0
check("harmonics", bool(ok), "sum_m S_lm^2 = r^(2l), l = 0..6")

# --------------------------------------------------------------------------
# 5 s functions at one centre
# --------------------------------------------------------------------------
pp, qq = sp.symbols("p q", positive=True)
coul = 2 * sp.pi ** sp.Rational(5, 2) / (pp * qq * sp.sqrt(pp + qq))
b1 = const * (sp.pi / pp) ** sp.Rational(3, 2) * (sp.pi / qq)
ok = sp.simplify((b1 / coul) ** 2 - const**2 / 4 * (pp + qq) / pp) == 0
lo, hi = float(const) / 2, float(const) / math.sqrt(2)
for p, q in ((1.0, 1.0), (0.02, 1e4), (3.0, 0.1)):
    rat = triple_bound(p, 0, q / 2, 0, q / 2, 0, 0.0) / float(coul.subs({pp: p, qq: q}))
    ok &= lo * (1 - 1e-12) <= rat <= hi * (1 + 1e-12)
check("ss-ratio", bool(ok), f"bound / (ss|s) in [{lo:.3f}, {hi:.3f}] at one centre")


# --------------------------------------------------------------------------
# Reference values: McMurchie-Davidson in 30 digits
# --------------------------------------------------------------------------
def hermite_e(a, b, ax, bx, li, lj):
    p = a + b
    px = (a * ax + b * bx) / p
    e = {(0, 0): [mp.exp(-a * b / p * (ax - bx) ** 2)]}
    for i in range(li + 1):
        for j in range(lj + 1):
            if (i, j) == (0, 0):
                continue
            low, d = ((i - 1, j), px - ax) if i else ((i, j - 1), px - bx)
            o = e[low]
            get = lambda t, o=o: o[t] if 0 <= t < len(o) else mp.mpf(0)
            e[(i, j)] = [
                get(t - 1) / (2 * p) + d * get(t) + (t + 1) * get(t + 1)
                for t in range(i + j + 1)
            ]
    return e[(li, lj)]


def boys(m_max, t):
    if t == 0:
        return [mp.mpf(1) / (2 * m + 1) for m in range(m_max + 1)]
    f = [mp.mpf(0)] * (m_max + 1)
    f[m_max] = mp.gammainc(m_max + mp.mpf(1) / 2, 0, t) / (
        2 * t ** (m_max + mp.mpf(1) / 2)
    )
    for m in range(m_max, 0, -1):
        f[m - 1] = (2 * t * f[m] + mp.exp(-t)) / (2 * m - 1)
    return f


def terf_g(m_max, S, s):
    """G_m = F_m - Delta_m, Delta_m the Poisson-tail sum of the book section."""
    f = boys(m_max, S)
    imax = int(2 * s + 60)
    pois = [mp.exp(-s)]
    for j in range(1, imax + 60):
        pois.append(pois[-1] * s / j)
    tail = [mp.mpf(0)] * (imax + 1)
    acc = mp.fsum(pois[imax + 1 :])
    for i in range(imax, -1, -1):
        tail[i] = acc
        acc += pois[i]
    row = [mp.exp(-S)]
    for i in range(1, imax + 1):
        row.append(row[-1] * S / i)
    ratio = [mp.mpf(1)]
    for i in range(1, imax + 1):
        ratio.append(ratio[-1] * (2 * i) / (2 * i + 1))
    out = []
    for m in range(m_max + 1):
        if m:
            row = [row[0]] + [row[i] - row[i - 1] for i in range(1, imax + 1)]
        out.append(f[m] - mp.fsum(ratio[i] * row[i] * tail[i] for i in range(imax + 1)))
    return out


def md_values(p, P, cp, a, A, ca, b, B, cb, w_, r0_):
    """(Coulomb, terf, terfc) of the Cartesian component (cp | ca cb)."""
    L = sum(cp) + sum(ca) + sum(cb)
    q = a + b
    d = [P[i] - (a * A[i] + b * B[i]) / q for i in range(3)]
    r2 = mp.fsum(v * v for v in d)
    th = p * q / (p + q)
    ph = th * w_**2 / (th + w_**2)
    f = boys(L, th * r2)
    g = terf_g(L, ph * r2, ph * r0_**2)
    pref = 2 * mp.pi ** mp.mpf("2.5") / (p * q * mp.sqrt(p + q))
    ep = [hermite_e(p, mp.mpf(0), P[i], P[i], cp[i], 0) for i in range(3)]
    ek = [hermite_e(a, b, A[i], B[i], ca[i], cb[i]) for i in range(3)]
    conv = []  # per axis: coefficient of R_t, ket sign folded in
    for i in range(3):
        c = [mp.mpf(0)] * (len(ep[i]) + len(ek[i]) - 1)
        for t, e1 in enumerate(ep[i]):
            for u, e2 in enumerate(ek[i]):
                c[t + u] += e1 * e2 * parity(u)
        conv.append(c)
    out = []
    for seeds in (
        [(-2 * th) ** n * f[n] for n in range(L + 1)],
        [(-2 * ph) ** n * mp.sqrt(ph / th) * g[n] for n in range(L + 1)],
    ):

        @lru_cache(None)
        def rtuv(n, t, u, v, seeds=tuple(seeds)):
            if t < 0 or u < 0 or v < 0:
                return mp.mpf(0)
            if t:
                return d[0] * rtuv(n + 1, t - 1, u, v) + (t - 1) * rtuv(
                    n + 1, t - 2, u, v
                )
            if u:
                return d[1] * rtuv(n + 1, t, u - 1, v) + (u - 1) * rtuv(
                    n + 1, t, u - 2, v
                )
            if v:
                return d[2] * rtuv(n + 1, t, u, v - 1) + (v - 1) * rtuv(
                    n + 1, t, u, v - 2
                )
            return seeds[n]

        out.append(
            pref
            * mp.fsum(
                conv[0][t] * conv[1][u] * conv[2][v] * rtuv(0, t, u, v)
                for t in range(len(conv[0]))
                for u in range(len(conv[1]))
                for v in range(len(conv[2]))
            )
        )
    return out[0], out[1], out[0] - out[1]


# --------------------------------------------------------------------------
# 6 reference: per axis, int dx1 dx2 f g exp(-u^2 (x1-x2)^2) by Gauss-Hermite
# (exact for polynomials), then the u integral on u = v / sqrt(1 - v^2)
# --------------------------------------------------------------------------
def coulomb_u_quadrature(p, P, cp, a, A, ca, b, B, cb):
    import numpy as np

    xh, wh = np.polynomial.hermite.hermgauss(12)
    q = a + b
    mu = a * b / q
    vg, wg = np.polynomial.legendre.leggauss(160)
    vg, wg = 0.5 * (vg + 1), 0.5 * wg
    tot = 0.0
    for v, wv in zip(vg, wg):
        u2 = v * v / (1 - v * v)
        prod = 1.0
        for i in range(3):
            Q = (a * A[i] + b * B[i]) / q
            # integrate x1 given x2: exponent p + u2, centre (p P + u2 x2)/(p + u2)
            g1 = p + u2
            red = q + p * u2 / g1
            c2 = (q * Q + p * u2 / g1 * P[i]) / red
            x2 = c2 + xh / math.sqrt(red)
            pre = math.exp(
                -mu * (A[i] - B[i]) ** 2 - q * p * u2 / (g1 * red) * (P[i] - Q) ** 2
            )
            x1 = (p * P[i] + u2 * x2[:, None]) / g1 + xh[None, :] / math.sqrt(g1)
            inner = ((x1 - P[i]) ** cp[i]) @ wh
            prod *= (
                pre
                / math.sqrt(red * g1)
                * float(
                    np.sum(wh * inner * (x2 - A[i]) ** ca[i] * (x2 - B[i]) ** cb[i])
                )
            )
        tot += wv * prod * (1 - v * v) ** -1.5
    return 2 / math.sqrt(math.pi) * tot


rng = random.Random(20261221)
worst = 0.0
for cp, ca, cb in (
    ((0, 0, 0),) * 3,
    ((1, 0, 1), (0, 1, 0), (1, 0, 0)),
    ((2, 1, 0), (0, 2, 0), (1, 1, 1)),
):
    p, a, b = 0.8, 1.3, 0.4
    P, A, B = ([rng.uniform(-1, 1) for _ in range(3)] for _ in range(3))
    mpv = lambda v: [mp.mpf(t) for t in v]
    c, _, _ = md_values(
        mp.mpf(p),
        mpv(P),
        cp,
        mp.mpf(a),
        mpv(A),
        ca,
        mp.mpf(b),
        mpv(B),
        cb,
        mp.mpf(1),
        mp.mpf(1),
    )
    worst = max(
        worst, abs(coulomb_u_quadrature(p, P, cp, a, A, ca, b, B, cb) - float(c))
    )
check("reference", worst < 1e-11, f"MD vs direct quadrature: {worst:.1e}")


# --------------------------------------------------------------------------
# 7 bound
# --------------------------------------------------------------------------
def comp(l):
    i = rng.randint(0, l)
    j = rng.randint(0, l - i)
    c = [i, j, l - i - j]
    rng.shuffle(c)
    return tuple(c)


def point(rad):
    return [rng.gauss(0, 1) * rad for _ in range(3)]


W = mp.mpf(1) / (mp.sqrt(2) * mp.mpf("1.7"))  # r0 = 0.9 Angstrom, curvature link
R0 = mp.mpf("1.7")
ratios = {}
n_samples = 420
for it in range(n_samples):
    lp, la, lb = (
        (0, 0, 0)
        if it < 60
        else (rng.randint(0, 4), rng.randint(0, 4), rng.randint(0, 4))
    )
    lo, hi = ((0.02, 0.2), (0.02, 1e4), (5.0, 1e4))[it % 3]
    e = [math.exp(rng.uniform(math.log(lo), math.log(hi))) for _ in range(3)]
    # Distances on the scale of the functions, so that the values are not all tiny.
    scale = rng.choice((0.0, 0.3, 1.0, 2.0)) / math.sqrt(min(e))
    P, A, B = point(scale), point(scale), point(scale)
    if it % 5 == 0:
        B = list(A)  # one-centre pair
    cp, ca, cb = comp(lp), comp(la), comp(lb)
    vals = md_values(
        mp.mpf(e[0]),
        [mp.mpf(t) for t in P],
        cp,
        mp.mpf(e[1]),
        [mp.mpf(t) for t in A],
        ca,
        mp.mpf(e[2]),
        [mp.mpf(t) for t in B],
        cb,
        W,
        R0,
    )
    bd = triple_bound(e[0], lp, e[1], la, e[2], lb, math.dist(A, B))
    if bd < 1e-280:
        continue
    for name, v in zip(("Coulomb", "terf", "terfc"), vals):
        ratios.setdefault(name, []).append((float(abs(v)) / bd, lp + la + lb))
ok = True
for name, rs in ratios.items():
    top = max(rs)
    nz = sorted(t for t, _ in rs if t > 1e-14)
    high = max(t for t, l in rs if l >= 4)
    ok &= top[0] <= 1.0
    print(
        f"   {name:8s} {len(rs)} triples: worst value/bound {top[0]:.3f} (total l = {top[1]}), "
        f"worst at total l >= 4 {high:.3f}, median {nz[len(nz) // 2]:.1e}"
    )
check(
    "bound",
    ok and max(ratios["Coulomb"])[0] > 0.5,
    "value <= bound, and the bound is approached",
)

# --------------------------------------------------------------------------
# 8 total: contracted (d | p p) with 4 x 5 x 5 primitives
# --------------------------------------------------------------------------
ok = True
seen = 0
for tau in (1e-10, 1e-6):
    for _ in range(3):
        ep, ea, eb = (
            [0.05 * 4.0**k * rng.uniform(0.8, 1.2) for k in range(n)] for n in (4, 5, 5)
        )
        co = lambda n: [rng.uniform(0.3, 2.0) for _ in range(n)]
        kp, ka, kb = co(4), co(5), co(5)
        P, A, B = point(1.0), point(1.5), point(1.5)
        cp, ca, cb = comp(2), comp(1), comp(1)
        n_triples = len(ep) * len(ea) * len(eb)
        cut = tau / n_triples
        lost = budget = mp.mpf(0)
        dropped = 0
        for p, c1 in zip(ep, kp):
            for a, c2 in zip(ea, ka):
                for b, c3 in zip(eb, kb):
                    bd = c1 * c2 * c3 * triple_bound(p, 2, a, 1, b, 1, math.dist(A, B))
                    if bd < cut:
                        dropped += 1
                        budget += bd
                        v = md_values(
                            mp.mpf(p),
                            [mp.mpf(t) for t in P],
                            cp,
                            mp.mpf(a),
                            [mp.mpf(t) for t in A],
                            ca,
                            mp.mpf(b),
                            [mp.mpf(t) for t in B],
                            cb,
                            W,
                            R0,
                        )[2]
                        lost += c1 * c2 * c3 * v
        seen += dropped
        ok &= abs(lost) <= budget <= tau
        print(
            f"   tau {tau:.0e}: dropped {dropped}/{n_triples}, lost {float(abs(lost)):.1e}, sum of bounds {float(budget):.1e}"
        )
# The guarantee is dropped * cut <= tau; check it at the extreme count as well.
ok &= n_triples * cut <= tau * (1 + 1e-12) and seen > 0
check("total", bool(ok), "error of the dropped set <= tau")

if FAILED:
    print("FAILED: " + ", ".join(FAILED))
    sys.exit(1)
print("all claims hold")
