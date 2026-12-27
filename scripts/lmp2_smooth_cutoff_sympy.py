#!/usr/bin/env python3
"""Sympy/numpy checks of the smooth cutoff of the amplitude-threshold methods.

Book: `book/src/13-local-mp2/07-smooth-cutoff.md#lmp2-smooth-cutoff`.

Conventions (book section `amplitude-lmp2`). A is the local MP2 operator
(A t)_ij = F t_ij + t_ij F - sum_k (f_ik t_kj + f_kj t_ik), D its diagonal, S
swaps a<->b, W = 2 - S, J[i,j,a,b] = (ia|jb), and t = -A^-1 J. A weight w in
[0, 1] per element, equal for ab and ba, gives the level shift
C = D (1/w^2 - 1) on the elements with w > 0; those with w = 0 are dropped.

The weight of an element with integrals x and y (its swap), threshold eps and
switch ratio rho: with m = ((|x|^p + |y|^p)/2)^(1/p), w = s(u),
u = ln(rho m/eps) / (ln rho - ln 2/p), p = 8 max(1, ln 2/ln rho).

Checks (each prints "FAIL [<name>]" when it fails; exit status nonzero):
  0  [weight-window] w = 1 where max(|x|, |y|) >= eps and w = 0 where it is
                     <= eps/rho, for ratios 1.01 to 20; and the second derivative
                     of w along a line through |x| = |y| has no jump there.
  1  [shift-form]    sympy, one element and its neighbour: with t = w y,
                     (w A w + (1 - w^2) D) y = -w J is (A + C) t = -J.
  2  [shift-limit]   sympy: as w -> 0 the amplitude -J/(D + C) of one element
                     is -w^2 J/D, and its energy w^2 times the full one.
  3  [upper-bound]   numpy, 3 occupied, 4 virtuals, generic Fock and integrals:
                     E* <= E_sharp(w > 0) <= E_w <= E_sharp(max >= eps) <= 0.
  4  [certificate]   E_w - E* = sigma + <W r, A^-1 r>, sigma = <W t, C t> >= 0,
                     with the UNSHIFTED residual r = J + A t; and
                     r = -C t on the kept elements.
  5  [line-search]   sigma + x^2/y with x = <W d, r>, y = <W d, A d> is a lower
                     bound for d = -r/D on the shifted and some dropped
                     elements.
  6  [union]         sympy: w = 1 - (1 - w1)(1 - w2) is 0 only where both are, 1
                     where either is, and has the two continuous derivatives of
                     w1 and w2.
  7  [ring-step]     numpy, the projected Riccati equation of local dRPA with B
                     and B + BT multiplied by w in the ring products: across
                     the point where one couple leaves, the energy changes
                     by O(delta).
  8  [ring-exact]    w = 1 everywhere is the untruncated Riccati solution: the
                     residual B + F(T) + BT + TB + TBT vanishes.
  9  [near-rotation] sympy: the mean square of g over a pair of equal energies
                     does not change when the pair turns, with one or both
                     virtuals of the element in the pair.
 10  [near-lift]     numpy, two orbitals of a 2x2 Fock block that nearly cross
                     and turn by 90 degrees within a path length c: over that
                     length the averaged gate changes by O(c), that of the
                     single orbital by O(1).
 11  [near-bound]    |g_ab| <= q_a p_b and |h_ab| <= u_a v_b give
                     gbar_ab <= qbar_a pbar_b + ubar_a vbar_b for g + h, with
                     qbar = sqrt(K q^2).
 12  [occupied-gate] numpy: with every F_ii equal, D o of the occupied gate
                     o = n/D, n_ij = sum_{k!=i} f_ik J_kj + sum_{k!=j} f_kj J_ik,
                     is what the occupied off-diagonal part of A adds to the
                     residual, over the common denominator, at t0 = -J/D; and n
                     is U_i^T B_j + B_i^T U_j with U_i = sum_{k!=i} f_ik B_k.
 13  [occupied-swap] n_ij(ab) = n_ji(ba), so the weight, an rms over the virtual
                     swap, gives one level shift for (ij, ab) and (ji, ba).
 14  [occupied-bound] |o_ab| <= u_ia q_jb + q_ia u_jb with q_ia = |B_ia| and
                     u_ia = |U_ia| / min_{jb} D.
 15  [tail-norm]     sympy: the norm of an orbital's coefficients on one atom does
                     not change when the atom's functions mix orthogonally, and
                     its largest coefficient does.
 16  [skip-bound]    numpy: beta = |P| |mu nu| sqrt(1 + (ro_m rv_n + rv_m ro_n)^2)
                     with norms over shells and orbitals is above every
                     |(C_mi C_na + C_ni C_ma) (P|mn)| and above the bound from
                     largest elements; sympy: a trace does not change when the
                     functions of a shell mix.
 17  [reach]         sympy: h = 1 - (1 - s1)(1 - s2) of two distances is 1 where
                     either is inside the window, 0 where both are outside, and
                     s has two zero derivatives at both ends.
 18  [reach-step]    numpy, eps = 0: the energy as one virtual passes the far end
                     changes by O(delta) with the factors h_a h_b on the weight,
                     and by a constant when it is dropped sharply.
 19  [reach-below]   numpy: with weight 1 where a sharp mask keeps an element and
                     any weight elsewhere, the energy is not above that of the
                     mask, nor below the one without a cutoff.

Independent routes: dense linear algebra on the flattened operator (3-5), limits
and identities in symbols (1, 2, 6, 9), a fixed-point solve compared across the threshold (7).

Mutations (each turns the named check red):
  - the root mean square (p = 2) with u = ln(rho m/eps)/ln rho [weight-window]
  - the larger of |x|, |y| in the place of m                  [weight-window]
  - the shift is D (1/w - 1)                                  [shift-form]
  - sigma is left out of the certificate                      [certificate]
  - sigma is counted twice in the lower bound                 [line-search]
  - the union is the larger of the two weights                [union]
  - the ring products read the undamped integrals             [ring-step]
  - the average runs over one virtual of the element only     [near-rotation]
  - every orbital has a gate of its own                       [near-lift]
  - the occupied couplings have the wrong sign                [occupied-gate]
  - only the couplings of the first occupied are read         [occupied-swap]
  - the tail weight reads the largest coefficient             [tail-norm]
  - one of the two orientations is left out of the bound      [skip-bound]
  - a virtual must be near both occupieds                     [reach]

Run: OPENBLAS_NUM_THREADS=1 python3 scripts/lmp2_smooth_cutoff_sympy.py
"""

import sys

import numpy as np
import sympy as sp

NO, NV = 3, 4
FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILED.append(name)


def s(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10 - 15 * u + 6 * u**2)


# ---------------------------------------------------------------- 0
def weight(x, y, eps, rho):
    x, y = np.abs(x), np.abs(y)
    p = 8 * max(1.0, np.log(2) / np.log(rho))
    big = np.maximum(np.maximum(x, y), 1e-300)
    ln_m = np.log(big) + np.log(0.5 * (1 + (np.minimum(x, y) / big) ** p)) / p
    return s((ln_m - np.log(eps / rho)) / (np.log(rho) - np.log(2) / p))


share = np.linspace(0, 1, 101)
window = all(
    np.all(weight(g, g * share, 1.0, rho) == 1)
    and np.all(weight(share / (g * rho), 1 / (g * rho), 1.0, rho) == 0)
    for rho in (1.01, 1.5, 2.0, 3.0, 20.0)
    for g in (1 + 1e-9, 1.7)
)
H = 1e-3
line = weight(0.7 + H * np.arange(-3, 4), 0.7, 1.0, 2.0)
bend = np.diff(line, 2) / H**2
check(
    "weight-window",
    window and np.abs(np.diff(bend)).max() < 0.02 * np.abs(bend).max(),
    f"second derivative at |x| = |y|: {bend.min():.2f} to {bend.max():.2f}",
)

# ---------------------------------------------------------------- 1, 2
w, w2, d, d2, h, j, j2, t, t2 = sp.symbols("w w2 d d2 h j j2 t t2", positive=True)
shift = d * (1 / w**2 - 1)
# row of element 1, coupled to element 2 by the off-diagonal h of A
y, y2 = t / w, t2 / w2
switched = w * (d * w * y + h * w2 * y2) + (1 - w**2) * d * y + w * j
shifted = (d + shift) * t + h * t2 + j
check("shift-form", sp.simplify(switched - w * shifted) == 0)

amp = -j / (d + shift)
check(
    "shift-limit",
    sp.simplify(amp + w**2 * j / d) == 0
    and sp.simplify(amp * j / (-(j**2) / d) - w**2) == 0
    and sp.limit(amp, w, 0) == 0,
)

# ---------------------------------------------------------------- model
rng = np.random.default_rng(7)


def sym(n, lo, hi, off):
    m = off * rng.standard_normal((n, n))
    return (m + m.T) / 2 + np.diag(np.linspace(lo, hi, n))


F_OO = sym(NO, -1.0, -0.6, 0.05)
F_VV = sym(NV, 0.4, 1.2, 0.08)
B3 = rng.standard_normal((9, NO, NV)) * np.exp(-1.5 * rng.random((1, NO, NV)))
J = 0.03 * np.einsum("pia,pjb->ijab", B3, B3)
N = NO * NO * NV * NV


def a_op(t):
    return (
        np.einsum("ac,ijcb->ijab", F_VV, t)
        + np.einsum("ijac,cb->ijab", t, F_VV)
        - np.einsum("ik,kjab->ijab", F_OO, t)
        - np.einsum("kj,ikab->ijab", F_OO, t)
    )


def swap(t):
    return t.transpose(0, 1, 3, 2)


def wdot(x, y):
    return float(np.sum((2 * x - swap(x)) * y))


eye = np.eye(N).reshape(N, NO, NO, NV, NV)
A = np.array([a_op(e).ravel() for e in eye]).T
DIAG = np.diag(A).reshape(J.shape)
G = np.sqrt(0.5 * (J**2 + swap(J) ** 2))


def solve(weight):
    """t of (A + C) t = -J on w > 0, and C."""
    keep = weight.ravel() > 0
    c = np.zeros(N)
    c[keep] = DIAG.ravel()[keep] * (1 / weight.ravel()[keep] ** 2 - 1)
    m = (A + np.diag(c))[np.ix_(keep, keep)]
    t = np.zeros(N)
    t[keep] = -np.linalg.solve(m, J.ravel()[keep])
    return t.reshape(J.shape), c.reshape(J.shape)


LARGER = np.maximum(np.abs(J), np.abs(swap(J)))
eps = 3 * np.quantile(LARGER, 0.35)
WT = weight(J, swap(J), eps, 3.0)
assert 0.2 < np.mean(WT == 0) < 0.5 and 0.2 < np.mean((WT > 0) & (WT < 1))

t_full, _ = solve(np.ones_like(J))
t_sharp, _ = solve((WT > 0).astype(float))
t_core, _ = solve((LARGER >= eps).astype(float))
t_w, c_w = solve(WT)
e_full, e_sharp, e_w, e_core = (wdot(x, J) for x in (t_full, t_sharp, t_w, t_core))
check(
    "upper-bound",
    e_full < e_sharp < e_w < e_core < 0,
    f"{e_full:.6f} < {e_sharp:.6f} < {e_w:.6f} < {e_core:.6f}",
)

# ---------------------------------------------------------------- 4, 5
r = J + a_op(t_w)
sigma = wdot(t_w, c_w * t_w)
quad = wdot(r, np.linalg.solve(A, r.ravel()).reshape(J.shape))
kept = WT > 0
check(
    "certificate",
    sigma > 0
    and abs((e_w - e_full) - (sigma + quad)) < 1e-12
    and np.abs(r + c_w * t_w)[kept].max() < 1e-12,
    f"{e_w - e_full:.3e} = {sigma:.3e} + {quad:.3e}",
)
cut = np.quantile(np.abs(r)[~kept], 0.5)
near = ((WT > 0) & (WT < 1)) | (~kept & ((np.abs(r) > cut) | (np.abs(swap(r)) > cut)))
dirn = np.where(near, -r / DIAG, 0.0)
x, yq = -wdot(dirn, r), wdot(dirn, a_op(dirn))
lower = sigma + x**2 / yq
check(
    "line-search",
    0.7 * (e_w - e_full) < lower <= e_w - e_full,
    f"{lower:.3e} <= {e_w - e_full:.3e}",
)

# ---------------------------------------------------------------- 6
g, k = sp.symbols("g k", real=True)
S = lambda u: u**3 * (10 - 15 * u + 6 * u**2)  # noqa: E731
wa, wb = sp.symbols("w_a w_b", nonnegative=True)
union = 1 - (1 - wa) * (1 - wb)
corner = union.subs({wa: 0, wb: 0}) == 0 and all(
    sp.simplify(union.subs(v, 1) - 1) == 0 for v in (wa, wb)
)
# w1 = s(u), w2 = s(1 - u): no kink where they cross
u = sp.symbols("u", real=True)
path = union.subs({wa: S(u), wb: S(1 - u)})
half = sp.Rational(1, 2)
smooth = all(
    sp.limit(sp.diff(path, u, n), u, half, "-")
    == sp.limit(sp.diff(path, u, n), u, half, "+")
    for n in (1, 2)
)
check("union", bool(corner and smooth))

# ---------------------------------------------------------------- 7, 8
NN = NO * NV


def mat(x):
    return x.transpose(0, 2, 1, 3).reshape(NN, NN)


def tens(x):
    return x.reshape(NO, NV, NO, NV).transpose(0, 2, 1, 3)


def riccati(b, weight):
    keep = weight > 0
    c = np.where(keep, DIAG * (1 / np.where(keep, weight, 1.0) ** 2 - 1), 0.0)
    t = np.zeros_like(b)
    for _ in range(4000):
        bt = tens(mat(weight * b) @ mat(t))
        u_ = b + bt
        ring = tens(mat(t) @ mat(weight * u_))
        res = np.where(keep, a_op(t) + c * t + u_ + ring, 0.0)
        t = t - 0.7 * res / (DIAG + c)
        if np.abs(res).max() < 1e-15:
            break
    assert np.abs(res).max() < 1e-14, np.abs(res).max()
    return t, 0.5 * float(np.sum(t * b))


BR = 2 * J
t_r, _ = riccati(BR, np.ones_like(J))
bm, tm = mat(BR), mat(t_r)
full = bm + mat(a_op(t_r)) + bm @ tm + tm @ bm + tm @ bm @ tm
check("ring-exact", np.abs(full).max() < 1e-13)

# one couple of one pair and its mirror sit at the threshold: eps (1 + delta)
gr = 2 * G
at = (0, 1, 2, 3)
orbit = [(0, 1, 2, 3), (0, 1, 3, 2), (1, 0, 2, 3), (1, 0, 3, 2)]
eps_r = gr[at]


def across(delta, switch):
    g_ = gr.copy()
    for e in orbit:
        g_[e] = eps_r * (1 + delta)
    u_ = np.log(g_ / eps_r) / np.log(3.0)
    weight = switch(u_)
    return riccati(BR, weight)[1]


hard = lambda u_: (u_ > 0).astype(float)  # noqa: E731


def step(delta, switch):
    return abs(across(delta, switch) - across(-delta, switch))


s2, s3 = step(1e-2, s), step(1e-3, s)
h2, h3 = step(1e-2, hard), step(1e-3, hard)
check(
    "ring-step",
    s3 < 0.2 * s2 + 1e-13 and s3 < 1e-3 * h3 and h3 > 0.9 * h2 > 1e-9,
    f"smooth {s2:.1e} -> {s3:.1e}, sharp {h2:.1e} -> {h3:.1e}",
)

# ---------------------------------------------------------------- 9
th = sp.symbols("theta", real=True)
gs = sp.Matrix(3, 3, sp.symbols("g0:9", real=True))  # orbitals 0, 1 the pair, 2 alone
rot = sp.Matrix([[sp.cos(th), sp.sin(th), 0], [-sp.sin(th), sp.cos(th), 0], [0, 0, 1]])
KP = sp.Matrix([[1, 1, 0], [1, 1, 0], [0, 0, 2]]) / 2
turned = rot.T * gs * rot


def mean_square(g_):
    return KP * g_.multiply_elementwise(g_) * KP.T


moved = (mean_square(turned) - mean_square(gs)).applyfunc(sp.simplify)
single = sp.simplify(turned[0, 0] ** 2 - gs[0, 0] ** 2)
check("near-rotation", moved == sp.zeros(3, 3) and single != 0)

# ---------------------------------------------------------------- 10, 11
WINDOW = 0.1


def k_matrix(e):
    k = 1 - s(np.abs(e[:, None] - e[None, :]) / WINDOW)
    return k / k.sum(axis=1, keepdims=True)


def gbar(g_, e):
    k = k_matrix(e)
    return np.sqrt(k @ g_**2 @ k.T)


G2 = np.array([[1.0, 0.3], [0.3, -0.2]])


def gate_change(c, gate_of):
    vals = []
    for z in (-5 * c, 5 * c):
        e, v = np.linalg.eigh(np.array([[z, c], [c, -z]]))
        vals.append(gate_of(v.T @ G2 @ v, e))
    return np.abs(vals[1] - vals[0]).max()


m3, m4 = gate_change(1e-3, gbar), gate_change(1e-4, gbar)
o3, o4 = (gate_change(c, lambda g_, e: np.abs(g_)) for c in (1e-3, 1e-4))
check(
    "near-lift",
    m4 < 0.2 * m3 + 1e-13 and m4 < 1e-3 * o4 and o4 > 0.9 * o3 > 0.1,
    f"averaged {m3:.1e} -> {m4:.1e}, single {o3:.1e} -> {o4:.1e}",
)
ev = np.array([0.0, 0.03, 0.05, 0.4, 0.45])
q, p_, u1, v1 = rng.random((4, 5))
sign = rng.choice([-1.0, 1.0], (2, 5, 5)) * rng.random((2, 5, 5))
total = sign[0] * np.outer(q, p_) + sign[1] * np.outer(u1, v1)
root = lambda x_: np.sqrt(k_matrix(ev) @ x_**2)  # noqa: E731
slack = np.outer(root(q), root(p_)) + np.outer(root(u1), root(v1)) - gbar(total, ev)
check("near-bound", slack.min() > 0, f"smallest slack {slack.min():.1e}")

# ---------------------------------------------------------------- 12, 13, 14
F_OFF = F_OO - np.diag(np.diag(F_OO))
B_S = np.sqrt(0.03) * B3  # J = B_S^T B_S
U = np.einsum("ik,pka->pia", F_OFF, B_S)


def occupied(j_):
    left = np.einsum("ik,kjab->ijab", F_OFF, j_)
    right = np.einsum("kj,ikab->ijab", F_OFF, j_)
    return left + right


# one common occupied energy, so that D has no occupied index
e_o = -0.8
d_v = np.add.outer(np.diag(F_VV), np.diag(F_VV)) - 2 * e_o
t0 = -J / d_v
of_a = -np.einsum("ik,kjab->ijab", F_OFF, t0) - np.einsum("kj,ikab->ijab", F_OFF, t0)
n_occ = occupied(J)
from_factors = np.einsum("pia,pjb->ijab", U, B_S) + np.einsum("pia,pjb->ijab", B_S, U)
check(
    "occupied-gate",
    np.abs(n_occ / d_v - of_a).max() < 1e-13
    and np.abs(n_occ - from_factors).max() < 1e-13
    and np.abs(n_occ).max() > 1e-3,
)
mirror = np.abs(n_occ - n_occ.transpose(1, 0, 3, 2)).max()
no_swap = np.abs(n_occ - swap(n_occ)).max()
check(
    "occupied-swap",
    mirror < 1e-13 < 1e-4 < no_swap,
    f"{mirror:.1e}, ab alone {no_swap:.1e}",
)
norm = lambda x_: np.sqrt(np.sum(x_**2, axis=0))  # noqa: E731
d_low = np.diag(F_VV) + np.diag(F_VV).min() - 2 * np.diag(F_OO).max()
q_o, u_o = norm(B_S), norm(U) / d_low
bound = np.einsum("ia,jb->ijab", u_o, q_o) + np.einsum("ia,jb->ijab", q_o, u_o)
slack = bound - np.abs(n_occ / DIAG)
check("occupied-bound", slack.min() > 0, f"smallest slack {slack.min():.1e}")

# ---------------------------------------------------------------- 15
c_atom = sp.Matrix(3, 1, [sp.Rational(3, 5), sp.Rational(1, 3), sp.Rational(1, 7)])


def tail_norm(c_):
    return sp.sqrt(sum(x_**2 for x_ in c_))


def tail_max(c_):
    return sp.Max(*[sp.Abs(x_) for x_ in c_])


turned_c = rot * c_atom
at_quarter = turned_c.subs(th, sp.pi / 4)
check(
    "tail-norm",
    sp.simplify(tail_norm(turned_c) ** 2 - tail_norm(c_atom) ** 2) == 0
    and sp.simplify(tail_max(at_quarter) - tail_max(c_atom)) != 0,
)

# ---------------------------------------------------------------- 16
slack = []
for _ in range(300):
    # one function in the first shell, so that the bound is nearly reached
    np_, nm, nn, no_, nv_ = 2, 1, 3, 1, 2
    aux, pair = rng.standard_normal((6, np_)), rng.standard_normal((6, nm, nn))
    x3 = np.einsum("xp,xmn->pmn", aux, pair)  # (P|mn), |.| <= |P| |mn|
    co_m, co_n = rng.standard_normal((nm, no_)), rng.standard_normal((nn, no_))
    cv_m, cv_n = rng.standard_normal((nm, nv_)), rng.standard_normal((nn, nv_))
    direct = np.einsum("mi,na,pmn->pmnia", co_m, cv_n, x3)
    exchange = np.einsum("ni,ma,pmn->pmnia", co_n, cv_m, x3)
    fro = np.linalg.norm
    cross = fro(co_m) * fro(cv_n) + fro(cv_m) * fro(co_n)
    beta = fro(aux) * fro(pair) * np.sqrt(1 + cross**2)
    big = lambda x_: np.abs(x_).max()  # noqa: E731
    top = np.sqrt((aux**2).sum(0).max() * (pair**2).sum(0).max())
    sharp_bound = top * max(1.0, big(co_m) * big(cv_n) + big(cv_m) * big(co_n))
    slack.append(beta / max(np.abs(direct + exchange).max(), sharp_bound) - 1)
rot3 = rot  # an orthogonal mixing of three functions
diag = sp.Matrix(3, 3, sp.symbols("m0:9", real=True))
trace_kept = sp.simplify((rot3.T * diag * rot3).trace() - diag.trace()) == 0
# aligned vectors reach the bound up to the 1 under the root
one = np.full((1, 1), 30.0)
aligned = 2 * 30.0 * 30.0
tight = aligned / np.sqrt(1 + (fro(one) * fro(one) + fro(one) * fro(one)) ** 2)
check(
    "skip-bound",
    min(slack) >= 0 and trace_kept and 0.99 < tight <= 1,
    f"smallest slack {min(slack):.1e}, aligned {tight:.4f}",
)

# ---------------------------------------------------------------- 17, 18
s1, s2, x_ = sp.symbols("s1 s2 x", real=True)


def reach_of(p, q_):
    return 1 - (1 - p) * (1 - q_)


step = x_**3 * (10 - 15 * x_ + 6 * x_**2)
ends = [sp.diff(step, x_, k).subs(x_, at) for k in (1, 2) for at in (0, 1)]
check(
    "reach",
    sp.expand(reach_of(1, s2)) == 1
    and sp.expand(reach_of(s1, 1)) == 1
    and reach_of(0, 0) == 0
    and sp.expand(reach_of(s1, s2) - reach_of(s2, s1)) == 0
    and ends == [0, 0, 0, 0],
)


def energy_of(weight):
    t_, _ = solve(weight)
    return wdot(t_, J)


def at_distance(gap, smooth):
    """Virtual 3 at R' - gap from every occupied, the others whole."""
    s_ia = np.ones((NO, NV))
    s_ia[:, 3] = s(gap / 0.1) if smooth else float(gap > 0)
    h_a = 1 - (1 - s_ia[:, None]) * (1 - s_ia[None, :])  # [i, j, a]
    return energy_of(h_a[..., :, None] * h_a[..., None, :])


jump = {
    k: [abs(at_distance(g, k) - at_distance(-g, k)) for g in (1e-2, 1e-3)]
    for k in (1, 0)
}
check(
    "reach-step",
    jump[1][1] < 1e-3 * jump[1][0]
    and abs(jump[0][1] - jump[0][0]) < 1e-15 < jump[0][0],
    f"smooth {jump[1][0]:.1e} -> {jump[1][1]:.1e}, sharp {jump[0][0]:.1e}",
)

draw = np.random.default_rng(7)
below = []
for _ in range(20):
    kept = draw.random((NV,)) < 0.6
    s_ia = np.where(kept, 1.0, draw.random((NV,)))
    outer = energy_of(np.broadcast_to(np.outer(s_ia, s_ia), J.shape))
    mask = energy_of(np.broadcast_to(np.outer(kept, kept) * 1.0, J.shape))
    below.append((mask - outer, outer - energy_of(np.ones(J.shape))))
below = np.array(below)
check(
    "reach-below",
    below.min() > -1e-14 and below.max(axis=0).min() > 1e-9,
    f"least gain {below[:, 0].min():.1e}, least error left {below[:, 1].min():.1e}",
)

if FAILED:
    sys.exit("failed: " + ", ".join(FAILED))
print("all checks passed")
