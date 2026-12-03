"""Baseline resummations and singularity analysis of the MP series (pure numpy)."""

import numpy as np
from numpy.polynomial import polynomial as P


# ---------------------------------------------------------------- baselines (all return a CORRELATION energy)
def mp(E, n):  # MPn correlation energy = E2 + ... + En
    return float(np.sum(E[2 : n + 1]))


def mp25(E):
    return float(E[2] + 0.5 * E[3])


def geo(E):  # [0/1] Pade of f = E2 + E3 l + ...: E2 / (1 - E3/E2)
    return float(E[2] / (1.0 - E[3] / E[2]))


def pade11(E):  # [1/1] Pade of f from (E2,E3,E4)
    c0, c1, c2 = E[2], E[3], E[4]
    b1 = -c2 / c1
    a0, a1 = c0, c1 + b1 * c0
    return float((a0 + a1) / (1.0 + b1))


def pade_f(c, L, M):
    """[L/M] Pade of series c (coefficients c0..), evaluated at 1, plus its poles."""
    c = np.asarray(c, float)
    N = L + M
    if M == 0:
        return float(c[: L + 1].sum()), np.array([])
    A = np.array(
        [
            [c[L + i - j] if L + i - j >= 0 else 0.0 for j in range(1, M + 1)]
            for i in range(1, M + 1)
        ]
    )
    b = -c[L + 1 : L + M + 1]
    q = np.concatenate([[1.0], np.linalg.solve(A, b)])
    p = np.array(
        [sum(q[j] * c[i - j] for j in range(0, min(i, M) + 1)) for i in range(L + 1)]
    )
    val = p.sum() / q.sum()
    poles = np.roots(q[::-1]) if M > 0 else np.array([])
    return float(val), poles


def quad_approx(E, order=4):
    """Goodson-style quadratic approximant P E^2 + Q E + R = O(l^(order+1)), P,Q,R linear polynomials
    (6 unknowns, `order`+1 = 5 equations at MP4), fitted to the energy series shifted by E0 (the family is
    closed under constant shifts).  Branch: continuation of the root that is 0 at l=0 along real l in [0,1].
    Returns (corr_energy, complex_flag)."""
    e = np.array(E[: order + 1], float).copy()
    e[0] = 0.0
    n = order + 1
    # series of e^2
    e2 = P.polymul(e, e)[:n]
    A = np.zeros((n, 6))
    one = np.zeros(n)
    one[0] = 1.0
    for k in range(n):
        for d in range(2):  # coefficient of lam^d in P, Q, R
            for col, ser in ((d, e2), (2 + d, e), (4 + d, one)):
                if k - d >= 0:
                    A[k, col] = ser[k - d]
    u, s, vt = np.linalg.svd(A)
    x = vt[-1]
    p, q, r = x[0:2], x[2:4], x[4:6]

    def roots_at(l):
        a = p[0] + p[1] * l
        b = q[0] + q[1] * l
        c = r[0] + r[1] * l
        return np.roots([a, b, c]) if abs(a) > 1e-300 else np.array([-c / b])

    prev = 0.0
    cplx = False
    for l in np.linspace(0.0, 1.0, 401)[1:]:
        rt = roots_at(l)
        j = np.argmin(np.abs(rt - prev))
        prev = rt[j]
        if abs(np.imag(prev)) > 1e-12 and l == 1.0:
            cplx = True
    val = np.real(prev)
    return float(val), cplx


def quad_corr(E):
    """Quadratic approximant of the whole energy function; return correlation energy at l=1 (E(1)-E0-E1)."""
    val, cplx = quad_approx(E)
    return float(val - E[1]), cplx


def pole_factor(E, rho, order):
    """Resummation with the dominant pole at 1/rho removed by (1 - rho l): constrained [order-2 / 1] Pade of
    f = E2 + E3 l + ...  (order=3 -> uses MP3, order=4 -> uses MP4)."""
    c = E[2 : order + 1]
    d = c.copy()
    d[1:] = c[1:] - rho * c[:-1]
    return float(d.sum() / (1.0 - rho))


def kappa_mp2(num, den, kappa):
    return float(-np.sum(num * (1.0 - np.exp(-kappa * den)) ** 2 / den))


# ---------------------------------------------------------------- singularity analysis
def dominant_singularity(E, mmin=5, mmax=9):
    """Dominant singularity of E(l) from the exact series E[0..N]: nearest pole of [M/M] Pade (M=mmin..mmax,
    N=2M<=len-1), accepted if it persists (within 10% in |.|, 0.15 rad) in the neighbouring orders.
    Returns dict(mod, arg, real, n_used, ratio_est)."""
    c = np.asarray(E, float)[2:]  # correlation series f(l) with the l^2 factored out
    N = len(c) - 1
    cands = {}
    for M in range(mmin, mmax + 1):
        if 2 * M > N:
            break
        try:
            _, poles = pade_f(c, M, M)
        except np.linalg.LinAlgError:
            continue
        cands[M] = poles
    best = None
    Ms = sorted(cands)
    for M in Ms[1:]:
        for z in cands[M]:
            ok = False
            for z2 in cands[M - 1]:
                if abs(z - z2) < 0.1 * abs(z) + 1e-12:
                    ok = True
            if ok and (best is None or abs(z) < abs(best)):
                best = z
    # ratio test on the last terms
    tail = c[-6:]
    with np.errstate(all="ignore"):
        rr = tail[1:] / tail[:-1]
    ratio = float(np.median(rr))
    out = dict(ratio=ratio, pole=best)
    if best is not None:
        out.update(
            mod=float(abs(best)), arg=float(np.angle(best)), real=float(np.real(best))
        )
    else:
        out.update(mod=np.nan, arg=np.nan, real=np.nan)
    return out


def classify(sing, tol_arg=0.3):
    """front/back-door language (Olsen 1996 / Sergeev-Goodson 2006): by the sign of Re of the dominant singularity
    (back-door: -1 <= Re < 0 ... front-door: 0 < Re <= 1), |s| < 1 = divergent series."""
    if not np.isfinite(sing["mod"]):
        return "none-found"
    m, a = sing["mod"], sing["arg"]
    kind = (
        "real" if abs(a) < tol_arg or abs(abs(a) - np.pi) < tol_arg else "complex-pair"
    )
    door = "front-door" if np.cos(a) > 0 else "back-door"
    conv = "convergent" if m > 1 else "divergent"
    return f"{door} {kind} ({conv}, |s|={m:.2f}, arg={np.degrees(a):.0f}deg)"
