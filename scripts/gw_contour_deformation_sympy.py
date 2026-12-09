#!/usr/bin/env python3
"""Sympy proofs of the contour-deformation (CD) self-energy ferric-gw uses
(crates/ferric-gw/src/contour.rs; qp_continuation = "contour", the default,
for every state, and "hybrid" for states far from eps_F).

Theory: book/src/20-gw-bse/05-continuation-and-qp-equation.md, section
"Contour deformation" (#continuation-and-qp-equation-contour-deformation).
Prototype and measurements: scripts/prototypes/gw_continuation_proto.py.
Every claim asserts; the script exits nonzero on any failure.

  CD1  Residue decomposition. For a single-pole screened element
       W(i w') = -2 Om s/(w'^2 + Om^2) (claim 1 of gw_self_energy_sympy.py), the
       imaginary-axis integral of sigma.rs::sigma_c_at_z evaluated AT a real
       energy x, I(x) = -(1/pi) int_0^inf W(i w') a/(a^2 + w'^2) dw',
       a = x - e_n, plus the residue term
         R(x) = + W(x - e_n)   if e_n is virtual and e_F < e_n < x,
         R(x) = - W(e_n - x)   if e_n is occupied and x < e_n < e_F,
       equals the exact G0W0 pole s/(x - e_n -+ Om) in all four cases
       (virtual/occupied, x below/above e_n). Proven symbolically.
  CD2  The real-axis W is the imaginary-axis W at w'^2 = -Omega^2, and the
       code's route to it (contour.rs::RealFreqScreening::screened),
       W = v^T[(1 - Pi(Omega))^-1 - 1] v with
       Pi(Omega) = -pref sum_ia L_ia L_ia^T D_ia/(D_ia^2 - Omega^2) (pref 4
       closed shell, 2 per spin), equals the Casida pole sum
       sum_s (v.rho_s)^2 2 Om_s/(Omega^2 - Om_s^2) on a small random case
       (40 digits). The same function at Omega^2 = -w^2 is the imaginary-axis
       W, so one routine with a signed w^2 serves both.
  CD3  I + R is continuous at x = e_n: I jumps by -W(0) = 2s/Om as x crosses
       e_n, R switches on +W(0) for a virtual (-W(0) for an occupied).
  CD4  The product rule (sigma.rs::sigma_c_at_z_product, ported as
       gw_continuation_proto.ProductRule) evaluated at real z plus the
       residues reproduces the exact pole sum for a single-pole W at 40 nodes,
       for states 1.3 Ha and 4 Ha from e_F on both sides, and for a
       multi-pole W whose residue crosses an RPA pole.
  CD5  The gate. The hybrid continuation switches a state to CD when the
       Thiele fit's own amplification A = |Z| sqrt(sum_k |g_k f_k|^2 / 2),
       g_k = dC_N(x)/df_k, exceeds A_MAX (contour.rs::pade_amplification;
       the Rust g_k, pade.rs::PadeCF::node_sensitivity, is checked against a
       central difference by pade::tests::node_sensitivity_matches_finite_differences). (a) For circular complex noise the variance of the real
       part is half the squared modulus, so A is what the random 1e-13 draws
       of the prototype measure. (b) The forward-mode g_k of
       gw_continuation_proto.thiele_sensitivity equals an 80-digit central
       difference of the same continued fraction (N = 7).

  CD6  The residue offset (contour.rs::ContourSigma::residue_offset). The
       product rule replaces W(i w') by a polynomial P(x) in
       x = (w' - u0)/(w' + u0), and evaluates I at real a = x - e_n through
       the kernel term (i/2)[C(x1) - C(x2)], x1 = (a - i u0)/(a + i u0),
       x2 = 1/x1, with C(x0) = P(x0) ln((1 - x0)/(-1 - x0)) + (a part
       continuous at x0 = -1). As a -> 0+- both x1 and x2 tend to -1 (w' = 0)
       and the logarithms differ by -+ i pi, so I(0+-) = -+ P(-1)/2: the
       product-rule I jumps by -P(-1), the interpolant's W(i0), where the
       exact I jumps by -W(0) (CD3). A residue W(nu) + c with
       c = P(-1) - W(0) therefore makes the product-rule Sigma_c continuous
       at x = e_n. Proven symbolically (limit of the log difference), and
       numerically: a 12-node rule's kernel term at a = +-1e-12 against
       P(-1)/2 at 50 digits.

Negative controls: CD1 with the occupied residue's sign flipped must fail;
CD2 with the closed-shell prefactor 2 instead of 4 must fail; CD6 with the
log difference's sign flipped (LOG_JUMP_SIGN) must fail.

Mutations (each turns the script red):
  - R_OCC_SIGN from -1 to +1   (marker "FAIL [CD1]")
  - PREF_CLOSED from 4 to 2   (marker "FAIL [CD2]")
  - LOG_JUMP_SIGN from -1 to +1   (marker "FAIL [CD6]")

Run: python3 scripts/gw_contour_deformation_sympy.py
"""

import sys
from pathlib import Path

import numpy as np
import sympy as sp
from mpmath import mp, mpc, mpf, matrix, lu_solve

# The runner executes mutated copies from a temporary directory: fall back to
# the working directory's scripts/prototypes (the runner starts in the repo).
for _d in (Path(__file__).resolve().parent, Path.cwd() / "scripts"):
    if (_d / "prototypes" / "gw_continuation_proto.py").exists():
        sys.path.insert(0, str(_d / "prototypes"))
        break
from gw_continuation_proto import ProductRule  # noqa: E402

FAILED = []
R_OCC_SIGN = -1
PREF_CLOSED = 4
LOG_JUMP_SIGN = -1


def check(cond, tag, what):
    ok = bool(cond)
    print(f"  {'ok  ' if ok else 'FAIL'} [{tag}] {what}")
    if not ok:
        FAILED.append(f"[{tag}] {what}")


def is_zero(expr):
    return sp.simplify(sp.together(expr)) == 0


w = sp.symbols("w", positive=True)
Om, s, t = sp.symbols("Omega s t", positive=True)  # t = |a| > 0

W_imag = -2 * Om * s / (w**2 + Om**2)  # W(i w')


def W_real(nu):
    return 2 * Om * s / (nu**2 - Om**2)  # W(nu), nu real


def integral(a_sign):
    """I(x) with a = a_sign * t (t > 0), done by sympy."""
    a = a_sign * t
    return sp.simplify(-sp.integrate(W_imag * a / (a**2 + w**2), (w, 0, sp.oo)) / sp.pi)


print("=== CD1  residue decomposition")
I_pos, I_neg = integral(+1), integral(-1)  # x above / below e_n
check(is_zero(I_pos - s / (t + Om)), "CD1", "I(a>0) = s/(a + Om)")
check(is_zero(I_neg + s / (t + Om)), "CD1", "I(a<0) = -s/(|a| + Om)")
a = sp.symbols("a", real=True)
# virtual n: exact s/(x - e_n - Om)
check(
    is_zero(I_neg.subs(t, -a) - s / (a - Om)),
    "CD1",
    "virtual, x < e_n: I alone is exact (no residue)",
)
check(
    is_zero(I_pos.subs(t, a) + W_real(a) - s / (a - Om)),
    "CD1",
    "virtual, e_F < e_n < x: I + W(x - e_n) is exact",
)
# occupied n: exact s/(x - e_n + Om)
check(
    is_zero(I_pos.subs(t, a) - s / (a + Om)),
    "CD1",
    "occupied, x > e_n: I alone is exact (no residue)",
)
occ_cross = I_neg.subs(t, -a) + R_OCC_SIGN * W_real(-a)
check(
    is_zero(occ_cross - s / (a + Om)),
    "CD1",
    "occupied, x < e_n < e_F: I - W(e_n - x) is exact",
)
check(
    not is_zero(I_neg.subs(t, -a) - R_OCC_SIGN * W_real(-a) - s / (a + Om)),
    "CD1",
    "negative control: the opposite occupied residue sign is NOT exact",
)

print("=== CD2  real-axis W: continuation of W(iw) and the RI solve")
nu = sp.symbols("nu", positive=True)
check(
    is_zero(W_imag.subs(w**2, -(nu**2)) - W_real(nu)),
    "CD2",
    "W(nu) = W(i w')|_{w'^2 = -nu^2}",
)
mp.dps = 40
rng = np.random.default_rng(3)
naux, no, nv = 3, 2, 3
L = rng.standard_normal((naux, no * nv)) * 0.3
D = np.sort(rng.uniform(0.6, 1.8, no * nv))
v = rng.standard_normal(naux) * 0.4


def ri_solve(pref, s2):
    """v^T[(1 - Pi)^-1 - 1] v with Pi = -pref sum L L D/(D^2 + s2); s2 = w^2 on
    the imaginary axis, -Omega^2 on the real axis."""
    Pi = matrix(naux, naux)
    for P in range(naux):
        for Q in range(naux):
            Pi[P, Q] = -pref * sum(
                mpf(L[P, k]) * mpf(L[Q, k]) * mpf(D[k]) / (mpf(D[k]) ** 2 + s2)
                for k in range(len(D))
            )
    A = matrix(naux, naux)
    for P in range(naux):
        A[P, P] = 1
    A = A - Pi
    vv = matrix([mpf(x) for x in v])
    y = lu_solve(A, vv)
    return sum(vv[i] * (y[i] - vv[i]) for i in range(naux))


def casida_pole_sum(s2):
    """Closed-shell singlet Casida: C = D^2 + 4 D^1/2 L^T L D^1/2."""
    n = len(D)
    sd = [mp.sqrt(mpf(x)) for x in D]
    K = [
        [sum(mpf(L[P, i]) * mpf(L[P, j]) for P in range(naux)) for j in range(n)]
        for i in range(n)
    ]
    mp_C = matrix(n, n)
    for i in range(n):
        for j in range(n):
            mp_C[i, j] = (mpf(D[i]) ** 2 if i == j else 0) + 4 * sd[i] * K[i][j] * sd[j]
    E, Z = mp.eigsy(mp_C)
    tot = mpf(0)
    for k in range(n):
        om = mp.sqrt(E[k])
        xy = [sd[i] * Z[i, k] / mp.sqrt(om) for i in range(n)]
        rho = [
            mp.sqrt(2) * sum(mpf(L[P, i]) * xy[i] for i in range(len(D)))
            for P in range(naux)
        ]
        wv = sum(mpf(v[P]) * rho[P] for P in range(naux)) ** 2
        tot += -2 * om * wv / (s2 + om**2)
    return tot


worst = mpf(0)
for s2 in (mpf("0.09"), mpf("-0.25"), mpf("-2.89"), mpf("4.0")):
    worst = max(worst, abs(ri_solve(PREF_CLOSED, s2) - casida_pole_sum(s2)))
check(
    worst < mpf("1e-30"),
    "CD2",
    f"RI solve == Casida pole sum at w^2 in (0.09, -0.25, -2.89, 4): max diff {float(worst):.1e}",
)
check(
    abs(ri_solve(2, mpf("-0.25")) - casida_pole_sum(mpf("-0.25"))) > mpf("1e-6"),
    "CD2",
    "negative control: prefactor 2 (one spin of a closed shell) is a different W",
)

print("=== CD3  continuity at x = e_n")
jump_I = sp.limit(I_pos, t, 0) - sp.limit(I_neg, t, 0)
check(
    is_zero(jump_I - 2 * s / Om) and is_zero(W_imag.subs(w, 0) + 2 * s / Om),
    "CD3",
    "I jumps by 2s/Om = -W(0) as x crosses e_n upward",
)
check(is_zero(jump_I + W_real(0)), "CD3", "the virtual residue +W(0) cancels the jump")
check(
    is_zero(jump_I - R_OCC_SIGN * W_real(0)),
    "CD3",
    "the occupied residue -W(0) (switched on below e_n) cancels it from the other side",
)

print("=== CD4  product rule at real z + residues == pole sum")
pr = ProductRule(40, 1.0)


def cd_product(e_n, occ, oms, ss, ef, x):
    """CD for one state n with W = sum_k -2 Om_k s_k/(w^2 + Om_k^2)."""
    wk = np.array([np.sum(-2 * oms * ss / (f * f + oms**2)) for f in pr.freqs])
    aa = x - e_n
    iu0 = 1j * pr.u0
    x1 = (aa - iu0) / (aa + iu0)
    integ = (
        -(
            0.5j
            * (
                pr.cauchy(wk[None, :], np.array([x1]))
                - pr.cauchy(wk[None, :], np.array([1 / x1]))
            )
        )
        / np.pi
    )[0].real

    def wre(nu_):
        return float(np.sum(2 * oms * ss / (nu_ * nu_ - oms**2)))

    res = 0.0
    if not occ and ef < e_n < x:
        res = wre(x - e_n)
    if occ and x < e_n < ef:
        res = R_OCC_SIGN * wre(e_n - x)
    return integ + res


def exact(e_n, occ, oms, ss, x):
    return float(np.sum(ss / (x - e_n + (oms if occ else -oms))))


worst = 0.0
ef = -0.15
cases = [
    (
        0.20,
        False,
        np.array([0.9]),
        np.array([0.3]),
        ef + 1.3,
    ),  # virtual crossed, 1.3 Ha
    (0.20, False, np.array([0.9]), np.array([0.3]), ef + 4.0),
    (-0.50, True, np.array([0.9]), np.array([0.3]), ef - 1.3),  # occupied crossed
    (-0.50, True, np.array([0.9]), np.array([0.3]), ef - 4.0),
    (0.60, False, np.array([0.9]), np.array([0.3]), ef + 0.4),  # not crossed
    # multi-pole W, residue argument x - e_n = 0.95 above the first RPA pole 0.5
    (0.20, False, np.array([0.5, 0.8, 1.4]), np.array([0.1, 0.05, 0.2]), 1.15),
]
for e_n, occ, oms, ss, x in cases:
    worst = max(
        worst, abs(cd_product(e_n, occ, oms, ss, ef, x) - exact(e_n, occ, oms, ss, x))
    )
check(
    worst < 1e-10,
    "CD4",
    f"product-rule CD vs pole sum, 6 cases: max |diff| = {worst:.1e}",
)

print("=== CD5  the CD gate: the fit's own amplification")
# (a) E[(Re sum_k c_k xi_k)^2] = 1/2 sum |c_k|^2 for circular xi = (u + i v)/sqrt(2),
#     u, v independent unit normals: the A that random draws measure.
cr, ci = sp.symbols("c_r c_i", real=True)
u1, v1 = sp.symbols("u v", real=True)
re_term = sp.expand(sp.re((cr + sp.I * ci) * (u1 + sp.I * v1) / sp.sqrt(2)))
second = sp.expand(re_term**2)
# moments: E[u^2] = E[v^2] = 1, E[u v] = 0
moment = second.subs({u1 * v1: 0}).coeff(u1, 2) + second.subs({u1 * v1: 0}).coeff(v1, 2)
check(
    is_zero(moment - (cr**2 + ci**2) / 2),
    "CD5",
    "E[(Re c xi)^2] = |c|^2/2 for circular complex xi (terms add over k)",
)
# (b) the forward-mode derivative of the Thiele value (prototype
#     thiele_sensitivity, the port's A estimate) equals an independent route:
#     a central difference of the same continued fraction at 80 digits with
#     h = 1e-30 (truncation O(h^2), no rounding at that precision), N = 7.
from gw_continuation_proto import thiele_sensitivity  # noqa: E402

mp.dps = 80
zs = [mpc(-0.1, k / 3) for k in (1, 2, 4, 7, 11, 16, 22)]
poles_t = [
    (mpf("0.3"), mpf("-0.9")),
    (mpf("0.2"), mpf(2)),
    (mpf("0.14"), mpf("0.5")),
    (mpf("0.05"), mpf("-2.5")),
    (mpf("0.1"), mpf("3.1")),
]
fvals = [sum(wt / (z_ - pl) for wt, pl in poles_t) for z_ in zs]


def thiele_value(zs_, fs_, xx):
    gtab = list(fs_)
    coef = [gtab[0]]
    for p in range(1, len(zs_)):
        gtab = gtab[:p] + [
            (gtab[p - 1] - gtab[k]) / ((zs_[k] - zs_[p - 1]) * gtab[k])
            for k in range(p, len(zs_))
        ]
        coef.append(gtab[p])
    acc = 1
    for p in range(len(zs_) - 1, 0, -1):
        acc = 1 + coef[p] * (xx - zs_[p - 1]) / acc
    return coef[0] / acc


x_eval, hh = mpf("1.3"), mpf("1e-30")
g_exact = []
for k in range(len(zs)):
    fp = list(fvals)
    fm = list(fvals)
    fp[k] += hh
    fm[k] -= hh
    g_exact.append(
        complex(
            (thiele_value(zs, fp, x_eval) - thiele_value(zs, fm, x_eval)) / (2 * hh)
        )
    )
g_fwd = thiele_sensitivity(
    np.array([complex(z_) for z_ in zs]), np.array([complex(v_) for v_ in fvals]), 1.3
)
err = max(abs(a_ - b_) for a_, b_ in zip(g_exact, g_fwd)) / max(
    abs(a_) for a_ in g_exact
)
check(
    err < 1e-9,
    "CD5",
    f"forward-mode dC/df_k == 80-digit central difference: rel {err:.1e}",
)

print("=== CD6  the product rule's jump at a propagator energy")
a6, u6 = sp.symbols("a u0", positive=True)


def log_term(x0):
    return sp.log((1 - x0) / (-1 - x0))


def x1_of(av):
    return (av - sp.I * u6) / (av + sp.I * u6)


# a -> 0+: the difference of the two log terms; a -> 0-: substitute a -> -a.
d_plus = sp.limit(
    sp.simplify(log_term(x1_of(a6)) - log_term(1 / x1_of(a6))).rewrite(sp.log),
    a6,
    0,
    "+",
)
d_minus = sp.limit(
    sp.simplify(log_term(x1_of(-a6)) - log_term(1 / x1_of(-a6))).rewrite(sp.log),
    a6,
    0,
    "+",
)
check(
    sp.simplify(d_plus - LOG_JUMP_SIGN * sp.I * sp.pi) == 0
    and sp.simplify(d_minus + LOG_JUMP_SIGN * sp.I * sp.pi) == 0,
    "CD6",
    f"ln-term(x1) - ln-term(x2) -> {d_plus} (a -> 0+), {d_minus} (a -> 0-): -+ i pi",
)
# So the kernel term (i/2) P(-1) (-+ i pi) = +- pi P(-1)/2 and I = -Re/pi
# tends to -+ P(-1)/2. Numerically, with an independent 50-digit product
# rule: 12 Gauss-Legendre nodes mapped by w = u0 (1 + x)/(1 - x), node values
# of a smooth W, and the full Cauchy formula at a = +-1e-12.
mp.dps = 50
xs_gl, ws_gl = np.polynomial.legendre.leggauss(12)
xs6 = [mpf(float(v)) for v in xs_gl]
ws6 = [mpf(float(v)) for v in ws_gl]
u0_6 = mpf("0.5")
pk = [-mpf("0.3") / (1 + (u0_6 * (1 + xk) / (1 - xk)) ** 2) for xk in xs6]


def interp(x0):
    """Lagrange interpolant of pk at the nodes."""
    tot = 0
    for k, xk in enumerate(xs6):
        lk = 1
        for j, xj in enumerate(xs6):
            if j != k:
                lk *= (x0 - xj) / (xk - xj)
        tot += pk[k] * lk
    return tot


def cauchy6(x0):
    p0 = interp(x0)
    val = p0 * mp.log((1 - x0) / (-1 - x0))
    for k, xk in enumerate(xs6):
        # The GL weight of the product rule on [-1, 1] in x.
        val += ws6[k] * (pk[k] - p0) / (xk - x0)
    return val


def i_of(av):
    x1 = (av - 1j * u0_6) / (av + 1j * u0_6)
    return -mp.re(0.5j * (cauchy6(x1) - cauchy6(1 / x1))) / mp.pi


p_m1 = interp(mpf(-1))
up6, dn6 = i_of(mpf("1e-12")), i_of(mpf("-1e-12"))
err6 = max(abs(up6 + p_m1 / 2), abs(dn6 - p_m1 / 2)) / abs(p_m1)
check(
    err6 < 1e-9,
    "CD6",
    f"50-digit product rule at a = +-1e-12: I -> -+ P(-1)/2, rel {mp.nstr(err6, 3)}",
)

if FAILED:
    print(f"\nFAILED {len(FAILED)} check(s):")
    for f in FAILED:
        print("  " + f)
    sys.exit(1)
print("\nall checks passed")
