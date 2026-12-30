#!/usr/bin/env python3
"""The local fit and the imaginary-time response of the long-range dRPA of `rs-mp2-rpa`.

Theory: book/src/26-rs-mp2-rpa/10-imaginary-time.md (the local fit also in
book/src/13-local-mp2/08-robust-local-fit.md). Code: crates/ferric-rpa/src/lr_local_fit.rs,
lr_local_response.rs, time_quadrature.rs; crates/ferric-mp2/src/local_fit_factor.rs.

Conventions. V is the metric of the small set, B_i the integrals (P|ia) of occupied i, g the
diagonal of sqrt(1 - u), u the penalty of a function (0 inside the window, 1 outside), V_0 the
shell-diagonal part of V. The fit is c = g (g V g + u V_0)^-1 g B. The response is
chi(tau) = 4 sum_i Y_i Y_i^T, Y_i = sum_j O_ij c_j exp(-(eps_a - mu) tau / 2),
O = exp((F - mu) tau / 2), F the Fock matrix of the localized occupieds.

Checks (each prints "FAIL [<name>]" when it fails; the exit status is then nonzero)
  fit-global       u = 0 everywhere: c = V^-1 B and V c = B (symbolic)
  fit-block        the fit matrix has the diagonal shell blocks of V (symbolic)
  fit-outside      a shell with u = 1 has c = 0 and the others are fitted alone (symbolic)
  kernel-transform the integral of exp(-d t) cos(w t) over t from 0 to infinity is
                   d / (d^2 + w^2) (symbolic)
  exp-sum          12 to 20 times with a ridge give the kernel to 1e-4 with weights far
                   below those without a ridge (numpy)
  grid-bound       a kernel error with |error| d <= eps moves chi between -eps and +eps
                   times chi(0) in the order of positive matrices (numpy)
  half-propagator  O O^T = exp(M) for O = exp(M/2), M symmetric (symbolic)
  mu-drops         the shift mu is absent from sum_i Y_i Y_i^T (symbolic)
  canonical        sum_i Y_i Y_i^T of the localized occupieds, with the full F, is the
                   exponential sum of the canonical response function; the diagonal of F
                   alone is not (exact rationals, symbolic in tau)
  frequency-time   the cosine transform of chi(tau) is the response function of imaginary
                   frequency, prefactor 4 (exact rationals, symbolic in w)
  second-order     its integral over w of -tr(chi^2)/2 is the second-order term, twice the
                   opposite-spin energy (exact rationals, symbolic in w)
  one-mode-ring    the ring of one mode, the integral of ln det(1 + chi) - tr chi over 2 pi,
                   is (Omega - Delta - K)/2 (mpmath)
  positive         chi(tau) with the fade on the half propagator is positive semidefinite;
                   a fade on the whole propagator is not
  decay            the element of exp(A) of a banded A at distance r is below the tail of the
                   exponential series from order r/m; a full matrix breaks the bound
  fade-smooth      the fade 1 - s(t) is 1 at the inner end, 0 at the outer end, with two zero
                   derivatives at both (symbolic)

Run: OPENBLAS_NUM_THREADS=1 python3 scripts/lr_local_fit_sympy.py
"""

import math
import sys

import mpmath as mp
import numpy as np
import sympy as sp

FAILED = []


def check(name, cond, note=""):
    print(f"{'ok  ' if cond else 'FAIL'} [{name}] {note}")
    if not cond:
        FAILED.append(name)


def vanishes(mat, point):
    """True when the matrix of expressions is exactly zero. A point is tried first, so that
    a wrong identity is refused at once and only a right one goes through simplify."""
    if any(abs(complex(x.subs(point).evalf())) > 1e-12 for x in mat):
        return False
    return all(sp.simplify(x) == 0 for x in mat)


# ---- the local fit

a, b, c, d, e, f = sp.symbols("a b c d e f", positive=True)
V = sp.Matrix([[a, d, e], [d, b, f], [e, f, c]])
B = sp.Matrix(sp.symbols("B0 B1 B2"))


def fit(u):
    g = sp.diag(*[sp.sqrt(1 - x) for x in u])
    V0 = sp.diag(*[V[i, i] for i in range(3)])
    U = sp.diag(*u)
    M = g * V * g + U * V0
    return g * M.inv() * g * B, M


def fit_global():
    c0, _ = fit([0, 0, 0])
    ok = sp.simplify(c0 - V.inv() * B) == sp.zeros(3, 1)
    ok &= sp.simplify(V * c0 - B) == sp.zeros(3, 1)
    check("fit-global", ok, "c = V^-1 B, V c = B")


def fit_block():
    u1 = sp.symbols("u1", positive=True)
    _, M = fit([0, u1, 0])
    check("fit-block", sp.simplify(M[1, 1] - V[1, 1]) == 0, "diagonal block is V_PP")


def fit_outside():
    c3, _ = fit([0, 0, 1])
    keep = V[:2, :2].inv() * B[:2, :]
    ok = sp.simplify(c3[2]) == 0 and sp.simplify(c3[:2, :] - keep) == sp.zeros(2, 1)
    check("fit-outside", ok, "u = 1 leaves the other shells fitted alone")


# ---- the kernel

KERNEL_COS = sp.cos


def kernel_transform():
    dd, ww, tt = sp.symbols("d w t", positive=True)
    kernel = sp.integrate(sp.exp(-dd * tt) * KERNEL_COS(ww * tt), (tt, 0, sp.oo))
    check(
        "kernel-transform",
        sp.simplify(kernel - dd / (dd**2 + ww**2)) == 0,
        "integral of exp(-d t) cos(w t)",
    )


TIME_START = 0.02  # first time, in units of 1 / (largest energy)
TIME_STOP = 6.0  # last time, in units of 1 / (smallest energy)
RIDGE = 1e-7


def exp_sum():
    lo, hi = 0.57, 4.6
    d = lo * (hi / lo) ** (np.arange(400) / 399)
    nodes = np.tan(np.pi / 4 * (np.polynomial.legendre.leggauss(20)[0] + 1)) * 0.5
    target = np.stack([d * d / (d * d + w * w) for w in nodes], axis=1)

    def solve(n, ridge):
        t = np.exp(np.linspace(np.log(TIME_START / hi), np.log(TIME_STOP / lo), n))
        a = d[:, None] * np.exp(-d[:, None] * t[None, :])
        aa = np.vstack([a, ridge * np.eye(n)])
        ta = np.vstack([target, np.zeros((n, len(nodes)))])
        g = np.linalg.lstsq(aa, ta, rcond=1e-13)[0]
        return np.abs(a @ g - target).max(), np.abs(g).max()

    errs = [solve(n, RIDGE)[0] for n in (12, 16, 20)]
    plain = solve(16, 0.0)[1]
    ridged = solve(16, RIDGE)[1]
    ok = errs[0] < 1e-4 and errs[0] > errs[1] > errs[2] and ridged < 1e-2 * plain
    check(
        "exp-sum",
        ok,
        f"errors {errs[0]:.1e} {errs[1]:.1e} {errs[2]:.1e}; weights {ridged:.0f} vs {plain:.0f}",
    )


ERR_SCALE = 1.0  # the kernel error is ERR_SCALE * eps * (a function in [-1, 1]) / d


def grid_bound():
    rng = np.random.default_rng(11)
    eps = 3e-5
    ok = True
    for _ in range(20):
        b = rng.normal(size=(40, 6))  # rows: pairs (ia), columns: aux functions
        d = rng.uniform(0.5, 5.0, size=40)
        err = ERR_SCALE * eps * np.sin(7.0 * d) / d
        chi0 = 4 * (b.T * (1.0 / d)) @ b  # kernel 1/d at w = 0
        shift = 4 * (b.T * err) @ b  # what the error adds to chi(iw)
        low = np.linalg.eigvalsh(eps * chi0 - shift).min()
        high = np.linalg.eigvalsh(eps * chi0 + shift).min()
        ok &= min(low, high) > -1e-12 * np.linalg.norm(chi0)
    check("grid-bound", ok, "-eps chi(0) <= error <= eps chi(0)")


# ---- the response function

HALF = sp.Rational(1, 2)
MU_SIGN = -1  # exp(MU_SIGN * (eps_a - mu) tau / 2) on the virtual side (mu-drops check)
USE_FULL_F = True  # the whole F, not its diagonal (canonical check)
TIME_FACTOR = 4  # chi(tau) = TIME_FACTOR sum_i Y_i Y_i^T
FREQ_FACTOR = 4  # Pi(iw) = FREQ_FACTOR sum_ia b b^T d / (w^2 + d^2)
SECOND = sp.Rational(1, 2)  # second-order term -SECOND tr(chi^2)
RING_NORM = 2  # the ring is the integral over 2 pi


def half_propagator():
    th, l1, l2 = sp.symbols("theta l1 l2", real=True)
    Z = sp.Matrix([[sp.cos(th), -sp.sin(th)], [sp.sin(th), sp.cos(th)]])
    O = Z * sp.diag(sp.exp(l1 * HALF), sp.exp(l2 * HALF)) * Z.T
    ok = sp.simplify(O * O.T - Z * sp.diag(sp.exp(l1), sp.exp(l2)) * Z.T) == sp.zeros(
        2, 2
    )
    check("half-propagator", ok, "O O^T = exp(M)")


# A small closed-shell case in exact rationals: two localized occupieds, two virtuals, two
# auxiliary functions. The rotation (3/5, 4/5) takes the canonical occupieds to the localized
# ones; c[j] is the coefficient matrix (aux, virtual) of localized orbital j.
t, w, mu = sp.symbols("t w mu", positive=True)
Q = sp.Matrix(
    [[sp.Rational(3, 5), -sp.Rational(4, 5)], [sp.Rational(4, 5), sp.Rational(3, 5)]]
)
EPS_OCC = [-sp.Rational(3, 2), -1]
EPS_VIR = [sp.Rational(1, 2), 2]
COEF = [
    sp.Matrix([[1, 2], [-1, 1]]),
    sp.Matrix([[2, -1], [1, 3]]),
]
F_LOC = Q * sp.diag(*EPS_OCC) * Q.T


def propagator(tau, shift, full=True):
    """exp((F - shift) tau / 2) in the localized basis, with the full F or its diagonal."""
    if full:
        z = Q
        ev = EPS_OCC
        return z * sp.diag(*[sp.exp((x - shift) * tau * HALF) for x in ev]) * z.T
    return sp.diag(*[sp.exp((F_LOC[i, i] - shift) * tau * HALF) for i in range(2)])


def response(tau, shift, full=True, sign=-1):
    """chi(tau) = TIME_FACTOR sum_i Y_i Y_i^T over the localized occupieds."""
    o = propagator(tau, shift, full)
    vir = sp.diag(*[sp.exp(sign * (x - shift) * tau * HALF) for x in EPS_VIR])
    total = sp.zeros(2, 2)
    for i in range(2):
        y = sp.zeros(2, 2)
        for j in range(2):
            y += o[i, j] * COEF[j] * vir
        total += y * y.T
    return TIME_FACTOR * total


def canonical_pairs():
    """b_ia = sum_j Q_ji c_j[:, a]: the coefficients of the canonical occupieds."""
    return {
        (i, aa): sum((Q[j, i] * COEF[j][:, aa] for j in range(2)), sp.zeros(2, 1))
        for i in range(2)
        for aa in range(2)
    }


def canonical_exponential_sum(tau):
    pairs = canonical_pairs()
    out = sp.zeros(2, 2)
    for (i, aa), bv in pairs.items():
        out += bv * bv.T * sp.exp(-(EPS_VIR[aa] - EPS_OCC[i]) * tau)
    return 4 * out


def canonical():
    diff = response(t, 0, USE_FULL_F) - canonical_exponential_sum(t)
    check(
        "canonical",
        vanishes(diff, {t: 0.7}),
        "sum_i Y_i Y_i^T = canonical exponential sum",
    )


def mu_drops():
    diff = response(t, mu, sign=MU_SIGN) - response(t, 0, sign=MU_SIGN)
    check("mu-drops", vanishes(diff, {t: 0.7, mu: 0.3}), "mu is absent from the sum")


def pi_of_frequency():
    """4 sum_ia b b^T d / (w^2 + d^2) with the canonical coefficients."""
    out = sp.zeros(2, 2)
    for (i, aa), bv in canonical_pairs().items():
        dl = EPS_VIR[aa] - EPS_OCC[i]
        out += bv * bv.T * dl / (w**2 + dl**2)
    return FREQ_FACTOR * out


def frequency_time():
    chi = response(t, 0)
    cos_transform = chi.applyfunc(
        lambda x: sp.integrate(sp.expand(x) * sp.cos(w * t), (t, 0, sp.oo))
    )
    diff = cos_transform - pi_of_frequency()
    check(
        "frequency-time",
        vanishes(diff, {w: 0.9}),
        "cosine transform of chi(tau) is Pi(iw)",
    )


def second_order():
    pi = pi_of_frequency()
    integrand = -SECOND * (pi * pi).trace()
    integral = sp.integrate(sp.simplify(integrand), (w, 0, sp.oo)) / (RING_NORM * sp.pi)
    # twice the opposite-spin energy, sum over all (ia, jb) of -2 (ia|jb)^2 / (d_ia + d_jb)
    pairs = canonical_pairs()
    want = 0
    for (i, aa), bv in pairs.items():
        for (j, bb), bw in pairs.items():
            gap = (EPS_VIR[aa] - EPS_OCC[i]) + (EPS_VIR[bb] - EPS_OCC[j])
            want += -2 * (bv.T * bw)[0] ** 2 / gap
    check("second-order", sp.simplify(integral - want) == 0, f"{integral} = {want}")


def one_mode_ring():
    mp.mp.dps = 25
    ok = True
    for delta, k in [(1.3, 0.4), (0.57, 1.1), (3.0, 0.05)]:
        omega = mp.sqrt(delta * (delta + 2 * k))
        pi = lambda x: 2 * k * delta / (x**2 + delta**2)
        ring = mp.quad(lambda x: mp.log(1 + pi(x)) - pi(x), [0, 1, 10, mp.inf]) / (
            RING_NORM * mp.pi
        )
        ok &= abs(ring - (omega - delta - k) / 2) < 1e-15
    check("one-mode-ring", ok, "ring of one mode = (Omega - Delta - K)/2")


# ---- positivity and decay

CUT_HALF = True  # the fade acts on the half propagator, before the product


def positive():
    n = 12
    x = np.arange(n, dtype=float)
    lap = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    ev, z = np.linalg.eigh(-0.5 * lap)
    half = z @ np.diag(np.exp(ev * 3.0)) @ z.T
    near = (np.abs(x[:, None] - x[None, :]) <= 1).astype(float)
    if CUT_HALF:
        o = half * near
        s = o @ o.T
    else:
        s = (half @ half.T) * near
    low = np.linalg.eigvalsh(s).min()
    check(
        "positive", low > -1e-12 * np.linalg.norm(s), f"smallest eigenvalue {low:.2e}"
    )


BANDED = True


def decay():
    rng = np.random.default_rng(3)
    n, m = 40, 1
    a = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if abs(i - j) <= m or not BANDED:
                a[i, j] = rng.normal() * 0.4
    a = (a + a.T) / 2
    norm = np.linalg.norm(a, 2)
    import scipy.linalg as sl

    ex = sl.expm(a)
    ok = True
    for r in range(1, 14):
        order = math.ceil(r / m)
        tail = sum(norm**k / math.factorial(k) for k in range(order, 80))
        elem = max(abs(ex[i, i + r]) for i in range(n - r))
        ok &= elem <= tail * (1 + 1e-12)
    check("decay", ok, "element at distance r is below the series tail from order r/m")


def fade_smooth():
    u = sp.symbols("u")
    s = u**3 * (10 - 15 * u + 6 * u**2)
    fade = 1 - s
    ok = fade.subs(u, 0) == 1 and fade.subs(u, 1) == 0
    for order in (1, 2):
        dv = sp.diff(fade, u, order)
        ok &= dv.subs(u, 0) == 0 and dv.subs(u, 1) == 0
    check("fade-smooth", ok, "1 and 0 at the ends, two zero derivatives")


if __name__ == "__main__":
    for claim in (
        fit_global,
        fit_block,
        fit_outside,
        kernel_transform,
        exp_sum,
        grid_bound,
        half_propagator,
        mu_drops,
        canonical,
        frequency_time,
        second_order,
        one_mode_ring,
        positive,
        decay,
        fade_smooth,
    ):
        claim()
    print(f"\n{len(FAILED)} failed")
    sys.exit(bool(FAILED))
