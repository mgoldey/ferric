#!/usr/bin/env python3
"""The small fitting set of the long-range numbers of `delta-lr`.

Theory: book/src/26-rs-mp2-rpa/09-small-set.md; code:
crates/ferric-core/src/basis/shell_choice.rs,
crates/ferric-integrals/src/long_range_aux.rs,
crates/ferric-mo/src/metric_factor.rs (CrossDressing).

Checks
  damping          the erf self-repulsion of r^l exp(-p r^2) Y_lm, divided by the
                   Coulomb one, is (w^2/(w^2 + p/2))^(l+1/2), l = 0..5 (symbolic)
  angular-blocks   one-centre integrals of an isotropic interaction vanish
                   between different (l, m) and are equal for all m, l = 0..3
                   (symbolic)
  shell-residual   eliminating a whole shell from such a block leaves a
                   residual that is the same number for every m (symbolic)
  projection       the integrals fitted in a part of the set are the full
                   ones minus the residuals' repulsion, which has no negative
                   eigenvalue (Gaussian charges, closed form)
  terf-transform   the transform of terf(r)/r is that of erf(w r)/r times
                   cos(k r0) (symbolic)
  terf-bounded     the terf kernel in the erf metric has its eigenvalues in
                   [-1, 1] (Gaussian charges, closed form)
  signed-split     its positive and negative parts give the kernel back
  own-metric-pole  along a distance scan the terf metric becomes singular and
                   a fit in it has a pole; the erf-metric fit stays bounded by
                   the erf repulsion
  delta-order      an error in the integrals enters the long-range dRPA in
                   second order and the delta-lr correction in third order of the
                   interaction strength
  ring-sign        a smaller positive interaction makes the dRPA energy less
                   negative
  one-mode         the leading errors of one mode (symbolic)
  fade             the share of a near-null mode joins 0 and 1 with two
                   continuous derivatives (symbolic), and a fit through it has
                   no step where a hard limit has one

Run: OPENBLAS_NUM_THREADS=1 python3 scripts/rs_mp2_rpa_small_set_sympy.py
"""

import math
import sys

import numpy as np
import sympy as sp

FAILED = []


def check(name, cond, note=""):
    print(f"{'ok  ' if cond else 'FAIL'} [{name}] {note}")
    if not cond:
        FAILED.append(name)


# ---- one centre


def damping():
    k, p, w = sp.symbols("k p omega", positive=True)
    a = sp.symbols("a", positive=True)
    ok = True
    for l in range(6):
        # The transform of r^l exp(-p r^2) Y_lm is k^l exp(-k^2/4p) Y_lm times a
        # constant; the interactions are 4 pi/k^2, with exp(-k^2/4w^2) for erf.
        radial = sp.integrate(k ** (2 * l) * sp.exp(-a * k**2), (k, 0, sp.oo))
        ratio = radial.subs(a, 1 / (2 * p) + 1 / (4 * w**2)) / radial.subs(
            a, 1 / (2 * p)
        )
        claim = (w**2 / (w**2 + p / 2)) ** (l + sp.S.Half)
        ok &= sp.simplify(sp.powdenest(ratio / claim, force=True)) == 1
    check("damping", ok, "l = 0..5")


def real_harmonics(l, theta, phi):
    """Real spherical harmonics of degree l, orthonormal."""
    out = []
    for m in range(-l, l + 1):
        n = abs(m)
        norm = sp.sqrt(
            sp.Rational(2 * l + 1, 4)
            / sp.pi
            * sp.factorial(l - n)
            / sp.factorial(l + n)
        )
        x = sp.symbols("x")
        leg = sp.diff((x**2 - 1) ** l, x, l + n) / (2**l * sp.factorial(l))
        leg = sp.expand(leg).subs(x, sp.cos(theta)) * sp.sin(theta) ** n
        trig = (
            sp.S.One
            if m == 0
            else sp.sqrt(2) * (sp.cos(n * phi) if m > 0 else sp.sin(n * phi))
        )
        out.append(norm * leg * trig)
    return out


def isotropic(theta):
    """Angular part of the interaction's transform."""
    return 1 + 0 * sp.cos(theta) ** 2


def angular_blocks():
    theta, phi = sp.symbols("theta phi", real=True)
    ys = [(l, y) for l in range(4) for y in real_harmonics(l, theta, phi)]
    ok = True
    for i, (_, f) in enumerate(ys):
        for j, (_, g) in enumerate(ys[: i + 1]):
            inner = sp.integrate(sp.expand(f * g), (phi, 0, 2 * sp.pi))
            weight = isotropic(theta) * sp.sin(theta)
            value = sp.integrate(sp.expand(inner * weight), (theta, 0, sp.pi))
            ok &= sp.simplify(value - (1 if i == j else 0)) == 0
    check("angular-blocks", ok, f"{len(ys)} functions, l = 0..3")


def shell_residual():
    a, b, c, u, v = sp.symbols("a b c u v", positive=True)
    # Two eliminated shells of l = 1 and one that stays: S (x) 1.
    s = sp.Matrix([[a, b], [b, c]])
    t = sp.Matrix([[u], [v]])
    d = sp.symbols("d", positive=True)
    one = sp.eye(3)
    full, cross = sp.kronecker_product(s, one), sp.kronecker_product(t, one)
    left = d * one - cross.T * full.inv() * cross
    scalar = d - (t.T * s.inv() * t)[0]
    check("shell-residual", sp.simplify(left - scalar * one) == sp.zeros(3, 3))


# ---- Gaussian charges, closed form


def metric(x, p, omega, r0=0.0):
    """(P|Q) of s Gaussians with exponents p at the points x, scaled to unit
    charge, under [erf(w(r-r0)) + erf(w(r+r0))]/2r."""
    n = len(p)
    out = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            g = 1.0 / math.sqrt(1 / p[i] + 1 / p[j] + 1 / omega**2)
            r = np.linalg.norm(x[i] - x[j])
            if r < 1e-9:
                out[i, j] = 2 * g / math.sqrt(math.pi) * math.exp(-((g * r0) ** 2))
            else:
                out[i, j] = 0.5 * (math.erf(g * (r - r0)) + math.erf(g * (r + r0))) / r
    return out


OMEGA, R0 = 0.5125, 1.3795


def charges(seed=3, n=9):
    rng = np.random.default_rng(seed)
    return rng.uniform(-2.5, 2.5, size=(n, 3)), np.geomspace(0.15, 6.0, n)


def dressing(v):
    """W with W V W^T = 1."""
    return np.linalg.inv(np.linalg.cholesky(v))


def projection():
    x, p = charges()
    v = metric(x, p, OMEGA)
    keep, drop = np.array([0, 1, 2, 4, 6]), np.array([3, 5, 7, 8])
    c = np.random.default_rng(5).normal(size=(9, 7))
    full = c.T @ v @ c
    b = dressing(v[np.ix_(keep, keep)]) @ v[keep] @ c
    error = full - b.T @ b
    schur = v[np.ix_(drop, drop)] - v[np.ix_(drop, keep)] @ np.linalg.solve(
        v[np.ix_(keep, keep)], v[np.ix_(keep, drop)]
    )
    same = np.allclose(error, c[drop].T @ schur @ c[drop], atol=1e-11)
    check("projection", same and np.linalg.eigvalsh(error)[0] > -1e-11)
    return v


def terf_transform():
    r, k, w, r0 = sp.symbols("r k omega r0", positive=True)
    # 4 pi/k int_0^oo sin(k r) t(r) dr = 4 pi/k^2 int_0^oo cos(k r) t'(r) dr.
    t = (sp.erf(w * (r - r0)) + sp.erf(w * (r + r0))) / 2
    slope = sp.diff(t, r)
    y = sp.symbols("y", real=True)
    # t' is even: half the integral over the line, each Gaussian centred.
    gauss = sp.exp(-(w**2) * y**2) * w / sp.sqrt(sp.pi)
    even = sp.simplify(slope - (gauss.subs(y, r - r0) + gauss.subs(y, r + r0))) == 0
    centred = sp.integrate(gauss * sp.cos(k * y), (y, -sp.oo, sp.oo))
    value = sp.simplify((centred * 2 * sp.cos(k * r0)) / 2)
    want = sp.exp(-(k**2) / (4 * w**2)) * sp.cos(k * r0)
    check("terf-transform", even and sp.simplify(value - want) == 0)


def terf_kernel(x, p, omega=OMEGA, r0=R0):
    w = dressing(metric(x, p, omega))
    return w, w @ metric(x, p, omega, r0) @ w.T


def terf_bounded():
    low, high = 0.0, 0.0
    for seed in range(40):
        for r0 in (0.4, R0, 3.0):
            lam = np.linalg.eigvalsh(terf_kernel(*charges(seed), r0=r0)[1])
            low, high = min(low, lam[0]), max(high, lam[-1])
    ok = -1 - 1e-9 <= low < -0.05 and 0.5 < high <= 1 + 1e-9
    check("terf-bounded", ok, f"eigenvalues from {low:.3f} to {high:.3f}")


def signed_split():
    x, p = charges()
    w, m = terf_kernel(x, p)
    lam, u = np.linalg.eigh(m)
    j = metric(x, p, OMEGA) @ np.random.default_rng(1).normal(size=(9, 6))
    rows = np.sqrt(np.abs(lam))[:, None] * (u.T @ w @ j)
    pos, neg = rows[lam > 0], rows[lam <= 0]
    want = (w @ j).T @ m @ (w @ j)
    ok = len(neg) > 0 and np.allclose(pos.T @ pos - neg.T @ neg, want, atol=1e-11)
    check("signed-split", ok, f"{len(pos)} positive, {len(neg)} negative rows")


def own_metric_pole():
    x, p = charges(n=6)
    q = np.random.default_rng(2).normal(size=6)
    own, erf, bound, signs = [], [], [], set()
    for shift in np.linspace(0.0, 3.0, 3001):
        y = x.copy()
        y[3:, 0] += shift
        t = metric(y, p, OMEGA, R0)
        v = metric(y, p, OMEGA)
        rhs_t, rhs_v = t @ q + 0.1 * q, v @ q + 0.1 * q
        own.append(rhs_t @ np.linalg.solve(t, rhs_t))
        w, m = terf_kernel(y, p)
        d = w @ rhs_v
        erf.append(d @ m @ d)
        bound.append(d @ d)
        signs.add(np.linalg.slogdet(t)[0])
    own, erf, bound = map(np.array, (own, erf, bound))
    ok = signs == {-1.0, 1.0} and np.all(np.abs(erf) <= bound)
    largest = np.abs(np.diff(own)).max(), np.abs(np.diff(erf)).max()
    ok &= largest[0] > 1e2 * largest[1] and largest[1] < 0.05
    check(
        "own-metric-pole",
        ok,
        f"largest step along the scan: own {largest[0]:.1e}, erf {largest[1]:.1e}",
    )


# ---- the ring energy


def drpa(gaps, k):
    root = np.diag(np.sqrt(gaps))
    m = np.diag(gaps**2) + 2 * root @ k @ root
    return 0.5 * (np.sqrt(np.linalg.eigvalsh(m)).sum() - np.trace(np.diag(gaps) + k))


def second(gaps, k):
    return -0.5 * (k**2 / (gaps[:, None] + gaps[None, :])).sum()


def ring_model():
    rng = np.random.default_rng(11)
    b, c = rng.normal(size=(6, 8)), rng.normal(size=(2, 8))
    return rng.uniform(0.6, 2.0, 8), b.T @ b / 6, c.T @ c / 60


def delta_order():
    gaps, k, x = ring_model()

    def errors(s):
        ring = drpa(gaps, s * (k - x)) - drpa(gaps, s * k)
        return ring, ring - (second(gaps, s * (k - x)) - second(gaps, s * k))

    hi, lo = errors(2e-2), errors(1e-2)
    slopes = [math.log2(abs(a / b)) for a, b in zip(hi, lo)]
    ok = abs(slopes[0] - 2) < 0.05 and abs(slopes[1] - 3) < 0.05
    check("delta-order", ok, f"powers {slopes[0]:.3f} and {slopes[1]:.3f}")


def ring_sign():
    gaps, k, x = ring_model()
    ok = all(drpa(gaps, k - t * x) > drpa(gaps, k) for t in (1e-3, 0.1, 0.5, 1.0))
    check("ring-sign", ok)


def one_mode():
    k, d, e = sp.symbols("k Delta e", positive=True)
    ring = (sp.sqrt(d * (d + 2 * k)) - d - k) / 2
    shift = ring + k**2 / (4 * d)
    lead = [
        sp.series(sp.diff(f, k), k, 0, n).removeO() for f, n in ((ring, 2), (shift, 3))
    ]
    ok = sp.simplify(lead[0] + k / (2 * d)) == 0
    ok &= sp.simplify(lead[1] - 3 * k**2 / (4 * d**2)) == 0
    check("one-mode", ok)


def share(t):
    """The kept share of a mode, t = log10(eigenvalue / limit) in [0, 1]."""
    return t**3 * (10 - 15 * t + 6 * t**2)


def fade():
    t = sp.symbols("t")
    s = share(t)
    ok = all(
        sp.diff(s, t, n).subs(t, end) == (n == 0) * end
        for n in range(3)
        for end in (0, 1)
    )
    # A density along two modes; the smaller eigenvalue v falls through 1e-10.
    u, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(4, 4)))
    v = 1e-10 * 10 ** np.linspace(-0.5, 1.5, 401)

    def energies(kept):
        out = []
        for small in v:
            b = u @ np.array([math.sqrt(small), 1.0, 1.0, 1.0])
            e, m = np.linalg.eigh(u @ np.diag([small, 1.0, 2.0, 3.0]) @ u.T)
            w = kept(np.clip(np.log10(np.maximum(e, 1e-14) / 1e-10), 0, 1), e)
            out.append(((w * (m.T @ b)) ** 2 / np.maximum(e, 1e-14)).sum())
        return np.abs(np.diff(out)).max()

    smooth, hard = energies(lambda t, e: share(t)), energies(lambda t, e: e > 1e-10)
    ok &= smooth < 0.03 and hard > 0.99
    check("fade", ok, f"largest change {smooth:.3f}, with a hard limit {hard:.3f}")


if __name__ == "__main__":
    for claim in (
        damping,
        angular_blocks,
        shell_residual,
        projection,
        terf_transform,
        terf_bounded,
        signed_split,
        own_metric_pole,
        delta_order,
        ring_sign,
        one_mode,
        fade,
    ):
        claim()
    print(f"\n{len(FAILED)} failed")
    sys.exit(bool(FAILED))
