#!/usr/bin/env python3
"""Sympy/numpy checks of the matched local form of the lr-rings formulation of RS-MP2-RPA.

Book: `book/src/26-rs-mp2-rpa/08-matched-local.md#matched-local`. The energy is
E = E_MP2[C] - E_dMP2[lr] + E_dRPA[lr], with dMP2 the direct second-order
ring. The matched form evaluates the first two terms as Galerkin energies on
ONE kept set K of local amplitudes; the dRPA has no such mask.

Conventions. A is the local MP2 operator (A t)_ij = F t_ij + t_ij F -
sum_k (f_ik t_kj + f_kj t_ik), S swaps a<->b, W = 2 - S, J_x[i,j,a,b] =
(ia|jb)_x with C = s + l, t_x = A^-1 J_x (no minus sign, as LocalPairs.solve
returns it), and on the kept set t_x(K) = A_KK^-1 J_x,K, zero elsewhere:
    E_MP2[C](K) = -<W t_C(K), J_C>,   E_dMP2[lr](K) = -2 <t_l(K), J_l>.
G = A^-1 - A_KK^-1 (padded) is the missing part of the inverse, d_x = G J_x the
missing amplitude.

Checks (each prints "FAIL [<name>]" when it fails; exit status nonzero):
  1  [galerkin-error]   sympy, one pair, two virtuals, generic Fock elements,
                        the exchange couple {ab, ba} dropped: G A G = G and
                        S G = G S, so <d_x, A d_y> = <J_x, G J_y>.
  2  [matched-algebra]  sympy: with g_xy = <d_x, A d_y> symmetric bilinear and
                        x_C the exchange form, (2 g_CC - x_C) - 2 g_ll =
                        2 g_ss + 4 g_sl - x_C: the lr-lr direct term is gone.
  3  [complete-set]     numpy, 3 occupied, 4 virtuals, random rotations: at
                        K = everything the two terms are the canonical sums.
  4  [matched-error]    same model, truncated K: the energy differences equal
                        2 <d_s, A (d_C + d_l)> - <S d_C, A d_C>.
  5  [bracket]          e_C >= 0 and e_l >= 0, so -e_l <= error <= e_C; each
                        piece obeys its Cauchy-Schwarz bound in |.|_A; and
                        |error| < e_C where |d_l| < |d_C|.
  6  [indefinite-lr]    4 and 5 hold for J_l = B_C^T B_C - B_s^T B_s with
                        negative eigenvalues (the terf split).
  7  [second-order]     dropped amplitudes scaled by eta: error(eta) =
                        eta^2 error(1) on a swap-closed K.
  8  [open-set-linear]  the same with (a,b) kept and (b,a) dropped: a term
                        linear in eta is there.
  9  [integral-linear]  an error eta D in the integrals on K moves the matched
                        energy by eta (-2 <W t_C(K), D_C> + 4 <t_l(K), D_l>)
                        + O(eta^2).
  10 [short-range-form] -<t_s(K), w>, w = W J_C + 2 J_l - S J_l, has the error
                        <d_s, A G w>: linear in eta when only t_s is small.
  11 [unmatched-sets]   dMP2[lr] on another set K' leaves
                        2 <d_l, A d_l>_K - 2 <d_l, A d_l>_K' behind.
  12 [element-jump]     removing the elements e from K moves the matched energy
                        by 2 <s_e, Z (C_e + l_e)> - <S C_e, Z C_e>, with
                        x_e = t_x(K)_e and Z the Schur complement of e in K.
  13 [second-order-size] E_MP2[C] - E_dMP2[lr] = E_MP2[s] - 4 (s|l) + 2 (Ss|l)
                        + (Sl|l), (x|y) = <J_x, A^-1 J_y>, and |(Sx|y)| <=
                        |x| |y| in that norm.
  14 [far-pair]         sympy/mpmath, one dropped pair of dipoles at distance
                        R: R^6 times the unmatched direct error tends to a
                        constant; R^6 times the matched one tends to 0, for
                        erfc and for terfc.
  15 [switch-error]     element weights w in [0, 1], y from (w A w + (1 - w^2) D)
                        y = w J, t_w = w y: G_w = A^-1 - w (w A w + (1 - w^2)
                        D)^-1 w commutes with S, has no negative eigenvalue, and
                        gives the matched error 2 <J_s, G_w (J_C + J_l)> -
                        <S J_C, G_w J_C>; where w = 0, y = 0.
  16 [switch-order]     <J, G_w J> = |t - t_w|_A^2 + <t_w, P t_w>, P = (1 - w^2)
                        w^-2 D: linear in t - t_w (1 - w^2 for one element with
                        A = D = J = 1), and at most |t_D|_A^2, t_D the exact
                        amplitude where w < 1; w in {0, 1} is the Galerkin
                        inverse of check 1.
  17 [switch-smooth]    sympy: s(u) = u^3 (10 - 15 u + 6 u^2) meets 0 and 1 with
                        two zero derivatives; numpy, with the weights of the
                        code (whole from eps on, gone at eps / ratio): where one
                        exchange couple passes eps, the hard cutoff jumps by a
                        fixed amount and the smooth energy changes by O(delta),
                        and so it does where the power mean of the couple passes
                        eps / ratio and its weight leaves 0.

Independent routes: canonical closed-form sums (3), dense inverses of A for the
energies against the error forms (4, 6, 11, 12), rescaled exact solutions (7,
8), exact central differences (9), a finite difference of the kernels (14).

Mutations (each turns the named check red):
  - the direct ring energy counted once instead of twice      [complete-set]
  - the matched error form loses its cross term               [matched-error]
  - the kept set of check 7 is not swap-closed                [second-order]
  - the terfc kernel switches on at -r0 only                  [far-pair]
  - the Schur complement in the jump is replaced by A_ee      [element-jump]
  - the decoupled part of the switched operator is (1 - w) D  [switch-order]
  - the switch is u instead of the smoothstep                 [switch-smooth]

Run: OPENBLAS_NUM_THREADS=1 python3 scripts/rs_mp2_rpa_matched_local_sympy.py
"""

import sys

import mpmath as mp
import numpy as np
import sympy as sp

FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILED.append(name)


# --------------------------------------------------------------- 1, 2 symbolic
def symbolic():
    # one pair: its occupied diagonal only shifts F_aa and F_bb
    p, q, r = sp.symbols("F_aa F_bb F_ab", real=True)
    fvv, one = sp.Matrix([[p, r], [r, q]]), sp.eye(2)
    # t[a, b] flattened as aa, ab, ba, bb
    a = sp.kronecker_product(fvv, one) + sp.kronecker_product(one, fvv)
    s = sp.Matrix([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    keep = [0, 3]
    g = a.inv(method="ADJ").applyfunc(sp.cancel).as_mutable()
    kk = a.extract(keep, keep).inv(method="ADJ")
    for m, u in enumerate(keep):
        for n, v in enumerate(keep):
            g[u, v] = sp.cancel(g[u, v] - kk[m, n])
    zero = sp.zeros(4, 4)
    check(
        "galerkin-error",
        (g * a * g - g).applyfunc(sp.cancel) == zero
        and (s * g - g * s).applyfunc(sp.cancel) == zero
        and g != zero,
        "G A G = G, S G = G S",
    )
    ss, sl, ll, x = sp.symbols("g_ss g_sl g_ll x_C")
    cc = ss + 2 * sl + ll
    check(
        "matched-algebra",
        sp.expand((2 * cc - x) - 2 * ll - (2 * ss + 4 * sl - x)) == 0
        and sp.diff(2 * cc - x, ll) == 2,
        "2 g_ss + 4 g_sl - x_C, no g_ll",
    )


# ------------------------------------------------------------------ the model
NO, NV = 3, 4
SHAPE = (NO, NO, NV, NV)
RNG = np.random.default_rng(11)


def swap(x):
    return x.reshape(SHAPE).transpose(0, 1, 3, 2).ravel()


def mirror(x):
    return x.reshape(SHAPE).transpose(1, 0, 3, 2)


def w_of(x):
    return 2.0 * x - swap(x)


class Model:
    """Random orbital energies, rotated to a nondiagonal 'local' basis; J_C and
    J_s from factors, J_l = J_C - J_s (indefinite) or from its own factor."""

    def __init__(self, terf):
        self.eo = np.sort(RNG.uniform(-1.6, -0.6, NO))
        self.ev = np.sort(RNG.uniform(0.4, 2.0, NV))
        self.uo, self.uv = self.near_one(NO), self.near_one(NV)
        fo = self.uo.T @ np.diag(self.eo) @ self.uo
        fv = self.uv.T @ np.diag(self.ev) @ self.uv
        io, iv = np.eye(NO), np.eye(NV)
        self.a = (
            np.einsum("ik,jl,ac,bd->ijabklcd", io, io, fv, iv)
            + np.einsum("ik,jl,ac,bd->ijabklcd", io, io, iv, fv)
            - np.einsum("ik,jl,ac,bd->ijabklcd", fo, io, iv, iv)
            - np.einsum("ik,jl,ac,bd->ijabklcd", io, fo, iv, iv)
        ).reshape(NO * NO * NV * NV, -1)
        decay = 10.0 ** RNG.uniform(-1.5, 0.0, NO * NV)
        bs = 0.4 * RNG.standard_normal((9, NO * NV)) * decay
        bl = 0.3 * RNG.standard_normal((5, NO * NV)) * decay
        if terf:
            # a Coulomb factor unrelated to the short-range one
            bc = 0.4 * RNG.standard_normal((9, NO * NV)) * decay
            self.kl = bc.T @ bc - bs.T @ bs
        else:
            self.kl = bl.T @ bl
        self.s, self.l = self.pairs(bs.T @ bs), self.pairs(self.kl)
        self.c = self.s + self.l
        self.inv = np.linalg.inv(self.a)

    @staticmethod
    def near_one(n):
        x = 0.25 * RNG.standard_normal((n, n))
        return np.linalg.qr(np.eye(n) + x - x.T)[0]

    @staticmethod
    def pairs(k):
        return k.reshape(NO, NV, NO, NV).transpose(0, 2, 1, 3).ravel()

    def kept(self, eps):
        """The Eq-8 pattern of |J_C|: closed under swap and pair mirror."""
        x = np.abs(self.c)
        return np.maximum(x, swap(x)) > eps

    def galerkin(self, j, keep):
        """t(K) = A_KK^-1 J_K, zero on the dropped elements."""
        t = np.zeros_like(j)
        k = np.flatnonzero(keep)
        if k.size:
            t[k] = np.linalg.solve(self.a[np.ix_(k, k)], j[k])
        return t

    def full_term(self, j, keep):
        return -np.dot(w_of(self.galerkin(j, keep)), j)

    def direct_term(self, j, keep):
        return -2.0 * np.dot(self.galerkin(j, keep), j)

    def matched(self, keep, c=None, lr=None):
        c, lr = self.c if c is None else c, self.l if lr is None else lr
        return self.full_term(c, keep) - self.direct_term(lr, keep)

    def missing(self, j, keep):
        return self.inv @ j - self.galerkin(j, keep)

    def error_form(self, keep):
        d_s, d_l = self.missing(self.s, keep), self.missing(self.l, keep)
        d_c = d_s + d_l
        return 2.0 * d_s @ self.a @ (d_c + d_l) - swap(d_c) @ self.a @ d_c


def canonical(m):
    """The closed sums over canonical orbitals: E_MP2[C] and 2 E_OS[lr]."""

    def back(x):
        y = x.reshape(SHAPE)
        o, v = m.uo, m.uv
        return np.einsum("ik,jl,ac,bd,klcd->ijab", o, o, v, v, y, optimize=True)

    den = (
        m.ev[None, None, :, None]
        + m.ev[None, None, None, :]
        - m.eo[:, None, None, None]
        - m.eo[None, :, None, None]
    )
    c, lr = back(m.c), back(m.l)
    mp2 = -np.sum(c * (2.0 * c - c.transpose(0, 1, 3, 2)) / den)
    return mp2, 2.0 * -np.sum(lr * lr / den)


def close(x, y, rel=1e-11, scale=None):
    return abs(x - y) <= rel * (abs(y) if scale is None else scale)


def truncated(m):
    """Three kept sets that split the elements, from tight to loose."""
    x = np.sort(np.maximum(np.abs(m.c), swap(np.abs(m.c))))
    return [m.kept(x[int(q * x.size)]) for q in (0.2, 0.5, 0.8)]


def model_checks(terf):
    m = Model(terf)
    tag = "indefinite-lr" if terf else None
    all_kept = np.ones(m.c.size, bool)
    mp2, dmp2 = canonical(m)
    exact = m.matched(all_kept)
    scale = abs(mp2)
    if terf:
        low = np.linalg.eigvalsh(m.kl)[0]
        check("indefinite-lr", low < -1e-3, f"lowest eigenvalue of J_l {low:.3e}")
    check(
        tag or "complete-set",
        close(m.full_term(m.c, all_kept), mp2)
        and close(m.direct_term(m.l, all_kept), dmp2)
        and close(exact, mp2 - dmp2, scale=scale),
        f"E_MP2[C] {mp2:.10f}, E_dMP2[lr] {dmp2:.10f}",
    )
    for keep in truncated(m):
        got, form = m.matched(keep) - exact, m.error_form(keep)
        check(
            tag or "matched-error",
            abs(got) > 1e-7 * scale and close(got, form, 1e-11, scale),
            f"{keep.sum()}/{keep.size} kept: {got:+.6e} vs {form:+.6e}",
        )
        e_c = m.full_term(m.c, keep) - mp2
        e_l = m.direct_term(m.l, keep) - dmp2

        def norm(j, keep=keep):
            d = m.missing(j, keep)
            return np.sqrt(d @ m.a @ d)

        n_s, n_l, n_c = norm(m.s), norm(m.l), norm(m.c)
        d_s, d_l, d_c = (m.missing(j, keep) for j in (m.s, m.l, m.c))
        # best approximation: |d|_A <= |the dropped elements of t|_A
        cut = np.where(keep, 0.0, m.inv @ m.c)
        check(
            tag or "bracket",
            e_c > 0.0
            and e_l > 0.0
            and -e_l <= got <= e_c
            and abs(4.0 * d_s @ m.a @ d_l) <= 4.0 * n_s * n_l * (1 + 1e-12)
            and abs(swap(d_c) @ m.a @ d_c) <= n_c**2 * (1 + 1e-12)
            and n_c**2 <= (cut @ m.a @ cut) * (1 + 1e-12)
            and close(e_l, 2.0 * n_l**2, 1e-10, scale)
            # |d_l| < |d_C| is sufficient for the matched error to be smaller;
            # the indefinite model has it the other way, and loses
            and (n_l < n_c) == (not terf)
            and (abs(got) < e_c) == (not terf),
            f"-{e_l:.3e} <= {got:+.3e} <= {e_c:.3e}",
        )
    return m


# ---------------------------------------------------- 7, 8, 10 orders in eta
def one_sided(keep):
    """Drop one member of one kept exchange couple, and its pair mirror."""
    out = keep.copy().reshape(SHAPE)
    for i, j, a, b in np.argwhere(out):
        if a != b and i != j:
            out[i, j, a, b] = out[j, i, b, a] = False
            return out.ravel()
    raise RuntimeError("no exchange couple is kept")


def closed_set(keep):
    return keep  # swap-closed


def scaled(m, keep, eta, j):
    """J whose exact amplitude is that of j with the dropped part times eta."""
    t = m.inv @ j
    return m.a @ np.where(keep, t, eta * t)


def order_checks(m):
    base = truncated(m)[1]
    everything = np.ones(base.size, bool)

    def err(keep, eta):
        c, lr = scaled(m, keep, eta, m.c), scaled(m, keep, eta, m.l)
        return m.matched(keep, c, lr) - m.matched(everything, c, lr)

    keep = closed_set(base)
    r = [err(keep, h) / h**2 for h in (1.0, 0.1, 0.01)]
    check(
        "second-order",
        close(r[1], r[0], 1e-8) and close(r[2], r[0], 1e-6),
        f"error/eta^2 {r[0]:.8e} {r[1]:.8e} {r[2]:.8e}",
    )
    keep = one_sided(base)
    r = [err(keep, h) / h for h in (1e-3, 1e-4)]
    check(
        "open-set-linear",
        abs(r[1]) > 1e-6 and close(r[1], r[0], 1e-1),
        f"error/eta {r[0]:.5e} {r[1]:.5e}",
    )
    # only the short-range amplitude is small on the dropped elements
    w = w_of(m.c) + 2.0 * m.l - swap(m.l)
    keep = base

    def short(eta):
        s = scaled(m, keep, eta, m.s)
        got = np.dot(m.inv @ s - m.galerkin(s, keep), w)
        form = m.missing(s, keep) @ m.a @ m.missing(w, keep)
        return got, form

    (g1, f1), (g2, f2) = short(1e-2), short(1e-4)
    check(
        "short-range-form",
        close(g1, f1, 1e-7)
        and close(g2, f2, 1e-5)
        and close(g2 / 1e-4, g1 / 1e-2, 1e-4)
        and abs(g1) > 1e-8,
        f"error/eta {g1 / 1e-2:.6e} {g2 / 1e-4:.6e}",
    )


# ----------------------------------------------------------- 9, 11, 12, 13
def response_checks(m):
    loose, mid, tight = truncated(m)
    dc = m.pairs(np.cov(RNG.standard_normal((NO * NV, 30))) * 0.05)
    dl = m.pairs(np.cov(RNG.standard_normal((NO * NV, 30))) * 0.05)
    h = 1e-3
    fd = (
        m.matched(mid, m.c + h * dc, m.l + h * dl)
        - m.matched(mid, m.c - h * dc, m.l - h * dl)
    ) / (2 * h)
    want = -2.0 * w_of(m.galerkin(m.c, mid)) @ dc + 4.0 * m.galerkin(m.l, mid) @ dl
    check(
        "integral-linear",
        abs(want) > 1e-4 and close(fd, want, 1e-8),
        f"slope {fd:.10f} vs {want:.10f}",
    )

    got = m.direct_term(m.l, loose) - m.direct_term(m.l, tight)

    def lost(keep):
        d = m.missing(m.l, keep)
        return 2.0 * d @ m.a @ d

    mixed = m.full_term(m.c, tight) - m.direct_term(m.l, loose)
    check(
        "unmatched-sets",
        close(mixed - m.matched(tight), lost(tight) - lost(loose), 1e-10, abs(got))
        and abs(got) > 1e-7,
        f"left behind {mixed - m.matched(tight):.6e}",
    )

    drop = mid & ~tight
    e, k = np.flatnonzero(drop), np.flatnonzero(mid & tight)
    assert e.size and k.size and not (tight & ~mid).any()
    aee, aek = m.a[np.ix_(e, e)], m.a[np.ix_(e, k)]
    schur = aee - aek @ np.linalg.solve(m.a[np.ix_(k, k)], aek.T)
    tc, ts, tl = (m.galerkin(j, mid) for j in (m.c, m.s, m.l))
    jump = 2.0 * ts[e] @ schur @ (tc + tl)[e] - swap(tc)[e] @ schur @ tc[e]
    got = m.matched(tight) - m.matched(mid)
    check(
        "element-jump",
        abs(got) > 1e-7 and close(got, jump, 1e-10, abs(m.full_term(m.c, mid))),
        f"{e.size} elements leave: {got:+.8e} vs {jump:+.8e}",
    )

    def ip(x, y):
        return x @ m.inv @ y

    full = np.ones(m.c.size, bool)
    parts = m.full_term(m.s, full) - 4.0 * ip(m.s, m.l)
    parts += 2.0 * ip(swap(m.s), m.l) + ip(swap(m.l), m.l)
    ns, nl = np.sqrt(ip(m.s, m.s)), np.sqrt(ip(m.l, m.l))
    check(
        "second-order-size",
        close(m.matched(full), parts)
        and abs(ip(m.s, m.l)) <= ns * nl
        and abs(ip(swap(m.s), m.l)) <= ns * nl
        and abs(ip(swap(m.l), m.l)) <= nl * nl,
        f"cross {-4 * ip(m.s, m.l) + 2 * ip(swap(m.s), m.l):+.6e}, "
        f"lr exchange {ip(swap(m.l), m.l):+.6e}",
    )


# -------------------------------------------------------------- 14 far pairs
def terfc(r, om, r0):
    return (mp.erfc(om * (r - r0)) + mp.erfc(om * (r + r0))) / 2  # SWITCH


def dipole(kernel, r):
    """Coupling of two dipoles along the axis, -d^2 kernel/dr^2, by a finite
    difference in 40 digits; Coulomb gives -2/r^3."""
    h = mp.mpf("1e-10")
    return -(kernel(r + h) - 2 * kernel(r) + kernel(r - h)) / h**2


def far_pair():
    r = sp.symbols("R", positive=True)
    jc = -sp.diff(1 / r, r, 2)
    js = -sp.diff(sp.erfc(r) / r, r, 2)  # omega = 1
    std = sp.simplify(r**6 * jc**2)
    # J_C^2 - J_l^2 = J_s (2 J_C - J_s); erfc(R) < exp(-R^2)/(R sqrt(pi)) for
    # R > 0, so replacing it by that bound leaves elementary limits
    coef = sp.Poly(sp.expand(js), sp.erfc(r)).all_coeffs()
    bound = coef[0] * sp.exp(-(r**2)) / (r * sp.sqrt(sp.pi))
    rest = coef[1]
    top = sum(abs_term(t) for t in sp.Add.make_args(sp.expand(rest))) + abs_term(bound)
    matched = r**6 * top * (2 * abs_term(jc) + top)
    ok = std == 4 and sp.limit(matched, r, sp.oo) == 0
    ok = ok and len(coef) == 2
    ratios = []
    with mp.workdps(40):
        for kernel in (
            lambda x: mp.erfc(x) / x,
            lambda x: terfc(x, mp.mpf(1), mp.mpf(1)) / x,
        ):
            row = []
            for x in (3, 5, 8):
                x = mp.mpf(x)
                c, s = dipole(lambda y: 1 / y, x), dipole(kernel, x)
                row.append(abs(s * (2 * c - s)) / c**2)
            ratios.append([float(v) for v in row])
            ok = ok and row[0] > row[1] > row[2] and row[2] < mp.mpf("1e-15")
        # terfc must be the switch at +r0: near 1 well inside it, 0 outside
        ok = ok and terfc(mp.mpf("0.1"), mp.mpf(4), mp.mpf(2)) > 0.99
    check(
        "far-pair",
        bool(ok),
        "matched/unmatched at 3, 5, 8: "
        + "; ".join(", ".join(f"{v:.1e}" for v in row) for row in ratios),
    )


# ------------------------------------------------------- 15, 16, 17 the switch
def smoothstep(u):
    return u**3 * (10 - 15 * u + 6 * u**2)


def couple_mean(c, ratio):
    """The power mean of |c| and |swap(c)| that the weight reads, and its power."""
    p = 8.0 if ratio >= 2.0 else 8.0 * np.log(2.0) / np.log(ratio)
    return (0.5 * (np.abs(c) ** p + np.abs(swap(c)) ** p)) ** (1.0 / p), p


def switch_weights(c, eps, ratio):
    """1 where the larger of |c| and |swap(c)| is >= eps, 0 where their power
    mean is <= eps / ratio: the weight of `ferric_mp2::cutoff::Cutoff` (book 13.7)."""
    m, p = couple_mean(c, ratio)
    u = np.log(ratio * m / eps) / (np.log(ratio) - np.log(2.0) / p)
    return smoothstep(np.clip(u, 0.0, 1.0))


def switched_inverse(m, w):
    """w (w A w + (1 - w^2) D)^-1 w, and y -> the solution for each column."""
    d = np.diag(m.a)
    pen = (1.0 - w**2) * d
    inner = np.linalg.inv(w[:, None] * m.a * w + np.diag(pen))
    return w[:, None] * inner * w, inner * w


def switched_matched(m, w, c, lr):
    b, _ = switched_inverse(m, w)
    return -w_of(b @ c) @ c + 2.0 * (b @ lr) @ lr


def switch_checks(m):
    x = np.sort(np.maximum(np.abs(m.c), swap(np.abs(m.c))))
    ratio = 4.0
    eps = ratio * x[int(0.35 * x.size)]
    w = switch_weights(m.c, eps, ratio)
    b, y = switched_inverse(m, w)
    g = m.inv - b
    everything = np.ones(w.size, bool)
    got = switched_matched(m, w, m.c, m.l) - m.matched(everything)
    form = 2.0 * m.s @ g @ (m.c + m.l) - swap(m.c) @ g @ m.c
    perm = np.array([swap(row) for row in np.eye(w.size)])
    off, part = w == 0.0, (w > 0.0) & (w < 1.0)
    check(
        "switch-error",
        off.sum() > 5
        and part.sum() > 5
        and np.abs(perm @ g - g @ perm).max() < 1e-12
        and np.linalg.eigvalsh(0.5 * (g + g.T))[0] > -1e-12
        and abs(got) > 1e-7
        and close(got, form, 1e-10, abs(got))
        and not (y @ m.c)[off].any(),
        f"{off.sum()} off, {part.sum()} partial: {got:+.6e} vs {form:+.6e}",
    )
    t, tw, d = m.inv @ m.c, b @ m.c, np.diag(m.a)
    on = ~off
    penalty = np.sum((1.0 - w[on] ** 2) / w[on] ** 2 * d[on] * tw[on] ** 2)
    want = (t - tw) @ m.a @ (t - tw) + penalty
    keep = truncated(m)[1]
    plain, _ = switched_inverse(m, keep.astype(float))
    below = np.where(w < 1.0, t, 0.0)  # the exact amplitude below the cutoff
    # one element, A = D = J = 1: t_w = w y, and the error is J (t - t_w)
    w1, y1 = sp.symbols("w y", positive=True)
    one_y = sp.solve(w1 * w1 * y1 + (1 - w1**2) * y1 - w1, y1)[0]
    check(
        "switch-order",
        penalty > 1e-9
        and close(m.c @ g @ m.c, want, 1e-10)
        and m.c @ g @ m.c <= below @ m.a @ below
        and sp.expand(1 - w1 * one_y - (1 - w1**2)) == 0
        and np.abs(plain @ m.c - m.galerkin(m.c, keep)).max() < 1e-12,
        f"{m.c @ g @ m.c:.10e} vs {want:.10e}",
    )

    u = sp.symbols("u")
    ends = [
        sp.simplify(sp.diff(smoothstep(u), u, k).subs(u, v))
        for k in (0, 1, 2)
        for v in (0, 1)
    ]
    # scale one exchange couple (and its pair mirror) through the threshold
    i, j, a, bb = next(
        q for q in np.argwhere(m.c.reshape(SHAPE)) if q[0] != q[1] and q[2] != q[3]
    )
    one = np.zeros(SHAPE, bool)
    for q in ((i, j, a, bb), (i, j, bb, a), (j, i, bb, a), (j, i, a, bb)):
        one[q] = True
    one = one.ravel()
    # the hard cutoff reads the larger of the two, the switch their power mean
    whole_at = eps / np.maximum(np.abs(m.c), np.abs(swap(m.c)))[one][0]
    gone_at = eps / ratio / couple_mean(m.c, ratio)[0][one][0]
    assert whole_at > 0.0 and gone_at > 0.0

    def couple_weight(scale):
        return switch_weights(np.where(one, m.c * scale, m.c), eps, ratio)[one]

    def energies(scale):
        c = np.where(one, m.c * scale, m.c)
        lr = np.where(one, m.l * scale, m.l)
        whole = m.matched(everything, c, lr)
        size = np.maximum(np.abs(c), np.abs(swap(c)))
        hard = m.matched(size > eps, c, lr) - whole
        return hard, switched_matched(m, switch_weights(c, eps, ratio), c, lr) - whole

    steps, crossed = [], True
    for h in (1e-3, 1e-4):
        lo, hi = 1.0 - h, 1.0 + h
        (h0, s0), (h1, s1) = energies(lo * whole_at), energies(hi * whole_at)
        (_, t0), (_, t1) = energies(lo * gone_at), energies(hi * gone_at)
        crossed = crossed and not couple_weight(lo * gone_at).any()
        crossed = crossed and (couple_weight(hi * gone_at) > 0.0).all()
        steps.append((abs(h1 - h0), max(abs(s1 - s0), abs(t1 - t0))))
    check(
        "switch-smooth",
        ends == [0, 1, 0, 0, 0, 0]
        and crossed
        and close(steps[1][0], steps[0][0], 0.1)
        and steps[1][1] < 0.2 * steps[0][1]
        and steps[1][1] < 1e-2 * steps[1][0],
        f"hard {steps[0][0]:.3e} {steps[1][0]:.3e}, smooth {steps[0][1]:.3e} {steps[1][1]:.3e}",
    )


def abs_term(t):
    """|t| of one monomial in R, exp(-R^2) and constants, for R > 0."""
    c, rest = t.as_coeff_Mul()
    return abs(c) * rest


symbolic()
erf_model = model_checks(terf=False)
order_checks(erf_model)
response_checks(erf_model)
switch_checks(erf_model)
switch_checks(model_checks(terf=True))
far_pair()

if FAILED:
    print(f"\n{len(FAILED)} check(s) failed: {FAILED}")
    sys.exit(1)
print("\nall matched-local identities hold")
