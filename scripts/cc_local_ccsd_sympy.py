#!/usr/bin/env python3
"""Closed-shell CCSD and linearized CCSD in a localized basis, from RI factors.

Theory: `book/src/16-coupled-cluster/14-local-ccsd.md#local-ccsd-equations`.
Every check asserts; the script exits nonzero on any failure and prints
"FAIL [label]". `scripts/local_ccsd_proto.py` runs the functions of this file,
so the prototype's equations are the ones proven here.

Notation is that of `cc_local_ccd_sympy.py`: compound matrices over (ia), U =
2T - T~, S the virtual swap, P X = X + X^T. t = t1[i,a]. The factors are those
of (pq|rs) = sum_P B^P_pq B^P_rs, and the dressed ones (creation index by
a - sum_k t_ka k, annihilation index by i + sum_c t_ic c) are

    B^_ki = B_ki + sum_c B_kc t_ic,   B^_ac = B_ac - sum_k t_ka B_kc,
    B^_ai = B_ai + sum_c B^_ac t_ic - sum_k t_ka B_ki,   B^_kc = B_kc.

CCSD is the local CCD residual with V -> B^_ai B^_bj in the driver, B^_ai B_kc
in W1, J -> B^_ki B^_ac, dressed ladders and the dressed Fock matrix, and

    R1_ia = f^_ai + sum_kc U[ia,kc] f^_kc + sum_Pc B^_ac Y_ic - sum_Pk B^_ki Y_ka,
    Y^P_ia = sum_kc U[ia,kc] B^P_kc,
    E = sum V U + 2 g.g - sum_P,kl M_kl M_lk,  g = B_kc t_kc, M_kl = B_kc t_lc.

Checks (labels in brackets are printed and cited by the book):
  [dressing]       sympy: with a symbol for every element of a one-electron
                   matrix and of t1, exp(-t1) f exp(t1) has the blocks above.
  [linear-terms]   sympy: the linearized residual of `linear_residuals` equals
                   the terms of Hirata et al. (JCP 120, 2581, Eqs. 35-45) that
                   are linear in t1 and t2, index by index.
  [linear-part]    exact rationals: `linear_residuals` is the part of
                   `residuals` of first order in the amplitudes.
  [singles] [doubles] [energy]
                   against brute force, <mu| e^{-T} H e^T |0>, T = T1 + T2, with
                   non-diagonal occupied and virtual Fock blocks.
  [ladder-split]   the dressed particle ladder is the bare one, minus two terms
                   with one t1, plus one that is a hole-hole coefficient.
  [ccd-limit]      at t1 = 0 the doubles residual is that of local CCD.
  [symmetric]      the linear operator of LCCSD is symmetric in the metric G (2 on
                   singles, 2 - S on doubles) and positive on this model, so the
                   equations are the stationary condition of
                   2 <V, G t> + <t, G A t>, whose minimum is the energy.
  [domain-coupling] with the integrals that multiply t1 on the pair domains, of any
                   weights, the operator is still symmetric in G; weights of 1
                   change nothing.
  [mask-bound]     with the full intermediates, singles on any set and doubles
                   on a swap-closed pattern, the masked LCCSD energy is never
                   below the full one and falls when the pattern grows.

Mutations (each turns the script red with the marker given):
  - the sign of sum_k t_ka B_kc in B^_ac flipped (marker "FAIL [dressing]");
  - the exchange part of the singles coupling dropped (marker
    "FAIL [linear-terms]");
  - the hole term of the singles residual doubled (marker "FAIL [singles]");
  - the undressed (ia|kc) in W1 (marker "FAIL [doubles]");
  - the exchange term of the t1 t1 energy dropped (marker "FAIL [energy]");
  - weight 1 in place of 2 on the singles of G (marker "FAIL [symmetric]");
  - no weight on the singles side of the external coupling (marker
    "FAIL [domain-coupling]").
"""

import itertools
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy

# The runner copies a mutated script elsewhere and starts in the repository.
for _d in (Path(__file__).resolve().parent, Path.cwd() / "scripts"):
    if (_d / "cc_local_ccd_sympy.py").exists():
        sys.path.insert(0, str(_d))
        break
import cc_local_ccd_sympy as ccd  # noqa: E402
from cc_local_ccd_sympy import swap_virtuals  # noqa: E402

FAILED = []


def check(ok, label, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} [{label}] {detail}")
    if not ok:
        FAILED.append(label)


# ------------------------------------------------------------- the equations
def dot3(x, y, ax, ay):
    """Contract axis `ax` of x with axis `ay` of y."""
    return np.tensordot(x, y, axes=(ax, ay))


def dress_ac(b_ac, b_kc, t1, sign=-1):
    """B^_ac = B_ac - sum_k t_ka B_kc, on leading axes P."""
    return b_ac + sign * dot3(b_kc, t1, 1, 0).transpose(0, 2, 1)


def dress_blocks(x_ki, x_kc, x_ai, x_ac, t1):
    """The dressed blocks of any x[P,p,q]; x_ai is stored [P,i,a]."""
    y_ki = x_ki + dot3(x_kc, t1, 2, 1)
    y_ac = dress_ac(x_ac, x_kc, t1)
    y_ai = x_ai + dot3(y_ac, t1, 2, 1).transpose(0, 2, 1) - dot3(x_ki, t1, 1, 0)
    return y_ki, y_ai, y_ac


def dressed_fock(foo, fvv, boo, bov, bvv, t1):
    """(f^_ki, f^_kc, f^_ai as [i,a], f^_ac, g, M, energy of t1 t1)."""
    naux, no, nv = bov.shape
    g = bov.reshape(naux, no * nv).dot(t1.reshape(no * nv))
    m = dot3(bov, t1, 2, 1)  # M[P,k,l] = sum_c B_kc t_lc
    s = dot3(bvv, t1, 2, 1).transpose(0, 2, 1)  # S[P,l,a] = sum_d B_ad t_ld

    def coulomb(b):
        return 2 * np.tensordot(g, b, axes=(0, 0))

    def exchange(x, b):  # sum_Pl x[P,l,p] b[P,l,q]
        return np.tensordot(x, b, axes=((0, 1), (0, 1)))

    mt = m.transpose(0, 2, 1)  # [P,l,k]
    g_ki = foo + coulomb(boo) - exchange(mt, boo)
    g_kc = coulomb(bov) - exchange(mt, bov)
    g_ai = coulomb(bov) - exchange(s, boo).T
    g_ac = fvv + coulomb(bvv) - exchange(s, bov)
    f_ki, f_ai, f_ac = (
        x[0] for x in dress_blocks(g_ki[None], g_kc[None], g_ai[None], g_ac[None], t1)
    )
    return f_ki, g_kc, f_ai, f_ac, singles_energy(g, m)


def singles_energy(g, m, exchange=1):
    """sum [2(ia|jb) - (ib|ja)] t_ia t_jb."""
    return 2 * g.dot(g) - exchange * np.sum(m * m.transpose(0, 2, 1))


def gram(x, y):
    """sum_P x[P,p,q] y[P,r,s] as [p,q,r,s]."""
    naux = len(x)
    z = x.reshape(naux, -1).T.dot(y.reshape(naux, -1))
    return z.reshape(x.shape[1:] + y.shape[1:])


def pair_form(T, no, nv):
    """T[ia,jb] as a matrix [ij, ab]."""
    return T.reshape(no, nv, no, nv).transpose(0, 2, 1, 3).reshape(no * no, nv * nv)


def compound_form(t, no, nv):
    return t.reshape(no, no, nv, nv).transpose(0, 2, 1, 3).reshape(no * nv, no * nv)


def fock_and_ladders(T, foo, fvv, w_klij, w_acbd):
    """F(T) + HH(T) + PP(T); foo[k,i], fvv[a,c]; w_klij as [kl,ij]; w_acbd as
    [ab,cd]."""
    no, nv = len(foo), len(fvv)
    d = no * nv
    t = pair_form(T, no, nv)
    half = fvv.dot(T.reshape(no, nv, d)).transpose(1, 0, 2).reshape(d, d)
    half = half - foo.T.dot(T.reshape(no, nv * d)).reshape(d, d)
    ladders = w_klij.T.dot(t) + t.dot(w_acbd.T)
    return half + half.T + compound_form(ladders, no, nv)


def y_factor(bov, U):
    """Y[P,i,a] = sum_kc U[ia,kc] B_kc."""
    return bov.reshape(len(bov), -1).dot(U).reshape(bov.shape)


def singles_from_y(b_ki, b_ac, y, hole=1):
    """sum_Pc B_ac Y_ic - sum_Pk B_ki Y_ka."""
    particle = np.tensordot(y, b_ac, axes=((0, 2), (0, 2)))
    return particle - hole * np.tensordot(b_ki, y, axes=((0, 1), (0, 1)))


def residuals(ints, t1, T, cut=lambda x: x, half=0.5, dressed_w1=True):
    """CCSD (R1[i,a], R2[ia,jb], E). `cut` restricts every intermediate pair
    block; the energy is over the amplitudes given."""
    foo, fvv, boo, bov, bvv = ints
    naux, no, nv = bov.shape
    d = no * nv
    b_ki, b_ai, b_ac = dress_blocks(boo, bov, bov, bvv, t1)
    f_ki, f_kc, f_ai, f_ac, e1 = dressed_fock(foo, fvv, boo, bov, bvv, t1)
    Tx = swap_virtuals(T, no, nv)
    U = 2 * T - Tx
    V = gram(bov, bov).reshape(d, d)
    # doubles: the residual of local CCD on the dressed integrals
    Vc = cut(V)
    Vx = swap_virtuals(Vc, no, nv)
    K = cut(gram(b_ai, bov).reshape(d, d)) if dressed_w1 else Vc
    J = cut(gram(b_ki, b_ac).transpose(1, 2, 0, 3).reshape(d, d))
    M = cut(U.dot(Vc))
    W1 = K + half * (M - cut(T.dot(Vx)))
    W2 = J - half * cut(Tx.dot(Vx))
    m4 = M.reshape(no, nv, no, nv)
    fvv_t = f_ac - sum(m4[k, :, k, :] for k in range(no))
    foo_t = f_ki + sum(m4[:, c, :, c] for c in range(nv)).T
    w_klij = gram(b_ki, b_ki).transpose(0, 2, 1, 3).reshape(no * no, no * no)
    w_klij = w_klij + pair_form(Vc, no, nv).dot(pair_form(T, no, nv).T)
    w_acbd = gram(b_ac, b_ac).transpose(0, 2, 1, 3).reshape(nv * nv, nv * nv)
    x = cut(W1.dot(U)) - cut(W2.dot(T)) - swap_virtuals(cut(W2.dot(Tx)), no, nv)
    r2 = gram(b_ai, b_ai).reshape(d, d) + x + x.T
    r2 = r2 + fock_and_ladders(T, foo_t, fvv_t, w_klij, w_acbd)
    # singles
    r1 = f_ai + U.dot(f_kc.reshape(d)).reshape(no, nv)
    r1 = r1 + singles_from_y(b_ki, b_ac, y_factor(bov, U))
    return r1, r2, np.sum(V * U) + e1


def external_coupling(bov, bvv, t1, U, w):
    """sum_c (ac|jb) w_ij^c t_ic as [ia,jb] and sum_ja'b w_ij^c (ac|jb) U[ia,jb]
    as [i,c], with the weights w[i,j,c] of the pair domains."""
    naux, no, nv = bov.shape
    r1, r2 = np.zeros((no, nv), dtype=U.dtype), np.zeros_like(U)
    u, x = U.reshape(no, nv, no, nv), r2.reshape(no, nv, no, nv)
    for i, j in itertools.product(range(no), repeat=2):
        x[i, :, j, :] = dot3(bvv, w[i, j] * t1[i], 2, 0).T.dot(bov[:, j])
        y = bov[:, j].dot(u[i, :, j, :].T)  # [P, a]
        r1[i] += w[i, j] * np.tensordot(bvv, y, axes=((0, 1), (0, 1)))
    return r1, r2


def linear_residuals(
    ints, t1, T, cut=lambda x: x, driver=1, exchange=1, domains=None
):
    """LCCSD (R1[i,a], R2[ia,jb], E): the terms of `residuals` of order 0 and 1
    (driver = 0 leaves the linear operator alone). With `domains`, the weights
    w[i,j,a] of the pair domains, the integrals that multiply t1 are kept on
    those too: (ia|kc) and (ki|ac) as in the ring terms, and the c of (ac|jb) on
    the domain of (i,j)."""
    foo, fvv, boo, bov, bvv = ints
    naux, no, nv = bov.shape
    d = no * nv
    Tx = swap_virtuals(T, no, nv)
    U = 2 * T - Tx
    V = gram(bov, bov).reshape(d, d)
    J = cut(gram(boo, bvv).transpose(1, 2, 0, 3).reshape(d, d))
    s = dot3(bvv, t1, 2, 1).transpose(0, 2, 1)  # sum_c B_ac t_ic
    db = s - dot3(boo, t1, 1, 0)  # the first-order part of B^_ai
    x = gram(db, bov).reshape(d, d)
    # the products are not cut: the mask on the residual does that
    x = x + cut(V).dot(U) - J.dot(T) - swap_virtuals(J.dot(Tx), no, nv)
    w_klij = gram(boo, boo).transpose(0, 2, 1, 3).reshape(no * no, no * no)
    w_acbd = gram(bvv, bvv).transpose(0, 2, 1, 3).reshape(nv * nv, nv * nv)
    r2 = driver * V + x + x.T + fock_and_ladders(T, foo, fvv, w_klij, w_acbd)
    g = bov.reshape(naux, d).dot(t1.reshape(d))
    r1 = t1.dot(fvv.T) - foo.T.dot(t1) + 2 * np.tensordot(g, bov, axes=(0, 0))
    r1 = r1 - exchange * np.tensordot(boo, s, axes=((0, 1), (0, 1)))
    r1 = r1 + singles_from_y(boo, bvv, y_factor(bov, U))
    if domains is not None:
        full = 2 * V - exchange * gram(boo, bvv).transpose(1, 2, 0, 3).reshape(d, d)
        r1 = r1 + (cut(full) - full).dot(t1.reshape(d)).reshape(no, nv)
        d1, d2 = external_coupling(bov, bvv, t1, U, domains - 1)
        r1, r2 = r1 + d1, r2 + d2 + d2.T
    return r1, r2, np.sum(V * U)


# ----------------------------------------------------------------- [dressing]
def claim_dressing():
    no = nv = 2
    n = no + nv
    f = sympy.Matrix(n, n, lambda p, q: sympy.Symbol(f"f{p}{q}"))
    t = sympy.Matrix(no, nv, lambda i, a: sympy.Symbol(f"t{i}{a}"))
    op = sympy.zeros(n, n)  # T1 = sum t_ia a+_a a_i
    op[no:, :no] = t.T
    full = (sympy.eye(n) - op) * f * (sympy.eye(n) + op)
    assert op * op == sympy.zeros(n, n)  # so 1 -+ op are the exponentials
    a = np.array(f.tolist(), dtype=object)
    y_ki, y_ai, y_ac = dress_blocks(
        a[None, :no, :no],
        a[None, :no, no:],
        a[None, no:, :no].transpose(0, 2, 1),
        a[None, no:, no:],
        np.array(t.tolist(), dtype=object),
    )
    ref = np.array(full.tolist(), dtype=object)
    pairs = [
        (y_ki[0], ref[:no, :no]),
        (y_ai[0].T, ref[no:, :no]),
        (y_ac[0], ref[no:, no:]),
        (a[:no, no:], ref[:no, no:]),
    ]
    bad = sum(
        sympy.expand(x - y) != 0 for p in pairs for x, y in zip(p[0].flat, p[1].flat)
    )
    check(bad == 0, "dressing", f"{n * n} elements, {bad} differ")


# -------------------------------------------- [linear-terms] and [linear-part]
def claim_linear_terms():
    no = nv = 2
    d = no * nv
    R = range
    rng = np.random.default_rng(7)

    def rational(shape):
        flat = [sympy.Rational(int(n), 7) for n in rng.integers(-9, 10, np.prod(shape))]
        return np.array(flat, dtype=object).reshape(shape)

    # exact rational factors, symbols for the Fock blocks and the amplitudes
    boo, bvv = rational((3, no, no)), rational((3, nv, nv))
    boo, bvv = boo + boo.transpose(0, 2, 1), bvv + bvv.transpose(0, 2, 1)
    bov = rational((3, no, nv))

    def symmetric(name, n):
        return np.array(
            [
                [sympy.Symbol(f"{name}{min(p, q)}{max(p, q)}") for q in R(n)]
                for p in R(n)
            ],
            dtype=object,
        )

    foo, fvv = symmetric("o", no), symmetric("v", nv)
    t1 = np.array(
        [[sympy.Symbol(f"s{i}{a}") for a in R(nv)] for i in R(no)], dtype=object
    )
    t2 = np.empty((no, nv, no, nv), dtype=object)
    for i, a, j, b in itertools.product(R(no), R(nv), R(no), R(nv)):
        t2[i, a, j, b] = sympy.Symbol("t%d%d%d%d" % min((i, a, j, b), (j, b, i, a)))
    r1, r2, e = linear_residuals((foo, fvv, boo, bov, bvv), t1, t2.reshape(d, d))

    ovov, oovv = gram(bov, bov), gram(boo, bvv)
    ovvv, ooov = gram(bov, bvv), gram(boo, bov)
    oooo, vvvv = gram(boo, boo), gram(bvv, bvv)

    def t(i, j, a, b):
        return t2[i, a, j, b]

    bad = 0
    for i, a in itertools.product(R(no), R(nv)):
        ref = sum(fvv[a, c] * t1[i, c] for c in R(nv))
        ref -= sum(foo[k, i] * t1[k, a] for k in R(no))
        for k, c in itertools.product(R(no), R(nv)):
            ref += (2 * ovov[k, c, i, a] - oovv[k, i, a, c]) * t1[k, c]
            for e_ in R(nv):
                ref += (2 * ovvv[k, e_, a, c] - ovvv[k, c, a, e_]) * t(i, k, c, e_)
            for m in R(no):
                ref -= (2 * ooov[k, i, m, c] - ooov[m, i, k, c]) * t(k, m, a, c)
        bad += sympy.expand(r1[i, a] - ref) != 0

    def x_half(i, j, a, b):
        out = sum(ovvv[i, a, c, b] * t1[j, c] for c in R(nv))
        out -= sum(ooov[j, k, i, a] * t1[k, b] for k in R(no))
        out += sum(fvv[a, c] * t(i, j, c, b) for c in R(nv))
        out -= sum(foo[k, i] * t(k, j, a, b) for k in R(no))
        for k, c in itertools.product(R(no), R(nv)):
            out += (2 * ovov[k, c, i, a] - oovv[k, i, a, c]) * t(k, j, c, b)
            out -= ovov[k, c, i, a] * t(k, j, b, c) + oovv[k, i, b, c] * t(k, j, a, c)
        return out

    r2 = r2.reshape(no, nv, no, nv)
    for i, a, j, b in itertools.product(R(no), R(nv), R(no), R(nv)):
        ref = ovov[i, a, j, b] + x_half(i, j, a, b) + x_half(j, i, b, a)
        ref += sum(oooo[k, i, m, j] * t(k, m, a, b) for k in R(no) for m in R(no))
        ref += sum(vvvv[a, c, b, f] * t(i, j, c, f) for c in R(nv) for f in R(nv))
        bad += sympy.expand(r2[i, a, j, b] - ref) != 0
    ref = sum(
        (2 * ovov[i, a, j, b] - ovov[i, b, j, a]) * t(i, j, a, b)
        for i, a, j, b in itertools.product(R(no), R(nv), R(no), R(nv))
    )
    bad += sympy.expand(e - ref) != 0
    check(bad == 0, "linear-terms", f"{d + d * d + 1} expressions, {bad} differ")


def claim_linear_part():
    """R(x t) has degree 4 in x, so five points give its linear coefficient."""
    no, nv, naux = 2, 2, 3
    d = no * nv
    rng = np.random.default_rng(11)

    def rational(*shape):
        flat = [Fraction(int(n), 8) for n in rng.integers(-9, 10, np.prod(shape))]
        return np.array(flat, dtype=object).reshape(shape)

    def sym(x):
        return x + np.swapaxes(x, -1, -2)

    ints = (
        sym(rational(no, no)),
        sym(rational(nv, nv)),
        sym(rational(naux, no, no)),
        rational(naux, no, nv),
        sym(rational(naux, nv, nv)),
    )
    t1, T = rational(no, nv), sym(rational(d, d))
    half = Fraction(1, 2)
    at = {x: residuals(ints, x * t1, x * T, half=half) for x in (-2, -1, 0, 1, 2)}
    lin = linear_residuals(ints, t1, T, driver=0)
    zero = linear_residuals(ints, 0 * t1, 0 * T)
    ok = True
    for k in range(3):
        slope = Fraction(2, 3) * (at[1][k] - at[-1][k]) - Fraction(1, 12) * (
            at[2][k] - at[-2][k]
        )
        ok &= np.all(slope == lin[k]) and np.all(at[0][k] == zero[k])
    check(bool(ok), "linear-part", "exact rationals")


# ------------------------------------------------------- brute force and masks
def ints_of_ccd():
    no = ccd.NO
    b = ccd.B
    return ccd.FOO, ccd.FVV, b[:, :no, :no], b[:, :no, no:], b[:, no:, no:]


def claim_brute_force(ints):
    no, nv = ccd.NO, ccd.NV
    brute = ccd.Brute()
    for trial in range(2):
        t1 = ccd.rng.normal(scale=0.2, size=(no, nv))
        t2 = ccd.random_t2()
        e, r1_ref, r2_ref = brute.project(t2, t1)
        T = ccd.compound(t2)[0]
        r1, r2, energy = residuals(ints, t1, T)
        r2 = pair_form(r2, no, nv).reshape(no, no, nv, nv)
        d1, d2 = np.abs(r1 - r1_ref).max(), np.abs(r2 - r2_ref).max()
        check(
            d1 < 1e-11, "singles", f"trial {trial}: {d1:.1e} of {abs(r1_ref).max():.2f}"
        )
        check(
            d2 < 1e-11, "doubles", f"trial {trial}: {d2:.1e} of {abs(r2_ref).max():.2f}"
        )
        check(
            abs(energy - e) < 1e-12, "energy", f"trial {trial}: {abs(energy - e):.1e}"
        )
    r2 = residuals(ints, 0 * t1, T)[1]
    ref = ccd.residual(t2, ccd.INTS, (ccd.FOO, ccd.FVV)).transpose(0, 2, 1, 3)
    diff = np.abs(r2 - ref.reshape(r2.shape)).max()
    check(diff < 1e-12, "ccd-limit", f"{diff:.1e}")


def claim_ladder_split(ints):
    """sum_cd B^_ac B^_bd t_ij^cd = PP(T) - P sum_k t_ka Z_ij^kb
    + sum_kl t_ka t_lb G_kl,ij, Z_ij^kb = sum_cd (kc|bd) t_ij^cd,
    G_kl,ij = sum_cd (kc|ld) t_ij^cd: the stored factor B_ac stays symmetric."""
    _, _, _, bov, bvv = ints
    t1 = ccd.rng.normal(scale=0.2, size=(ccd.NO, ccd.NV))
    t2 = ccd.random_t2()
    b_ac = dress_ac(bvv, bov, t1)
    full = np.einsum("Pac,Pbd,ijcd->ijab", b_ac, b_ac, t2, optimize=True)
    z = np.einsum("Pkc,Pbd,ijcd->ijkb", bov, bvv, t2, optimize=True)
    g = np.einsum("Pkc,Pld,ijcd->ijkl", bov, bov, t2, optimize=True)
    one = np.einsum("ka,ijkb->ijab", t1, z)
    split = np.einsum("Pac,Pbd,ijcd->ijab", bvv, bvv, t2, optimize=True)
    split -= one + one.transpose(1, 0, 3, 2)
    split += np.einsum("ka,lb,ijkl->ijab", t1, t1, g, optimize=True)
    diff = np.abs(full - split).max()
    check(diff < 1e-13, "ladder-split", f"{diff:.1e}")


def claim_variational(ints):
    no, nv = ccd.NO, ccd.NV
    d = no * nv
    n = d + d * d

    def unpack(v):
        return v[:d].reshape(no, nv), v[d:].reshape(d, d)

    def metric(r1, r2):
        return np.concatenate(
            [2 * r1.ravel(), (2 * r2 - swap_virtuals(r2, no, nv)).ravel()]
        )

    swap = np.arange(d * d).reshape(d, d)
    pair = np.zeros((d * d, d * d))  # projector on T = T^T
    pair[np.arange(d * d), swap.ravel()] += 0.5
    pair[np.arange(d * d), swap.T.ravel()] += 0.5
    proj = np.eye(n)
    proj[d:, d:] = pair

    def operator(**kept):
        """metric * linear operator"""
        cols = []
        for k in range(n):
            x1, x2 = unpack(proj[:, k])
            cols.append(metric(*linear_residuals(ints, x1, x2, driver=0, **kept)[:2]))
        return proj @ np.array(cols).T

    a = operator()
    asym = np.abs(a - a.T).max()
    low = np.linalg.eigvalsh(a + 10 * (np.eye(n) - proj)).min()
    check(asym < 1e-12 and low > 0, "symmetric", f"{asym:.1e}, lowest {low:.3f}")

    w = ccd.rng.random((no, no, nv))
    w = 0.5 * (w + w.transpose(1, 0, 2))
    on = (w[:, :, :, None] * w[:, :, None, :]).transpose(0, 2, 1, 3).reshape(d, d)
    part = operator(cut=lambda x: on * x, domains=w)
    off, moved = np.abs(part - part.T).max(), np.abs(part - a).max()
    same = np.abs(operator(domains=np.ones_like(w)) - a).max()
    check(
        off < 1e-12 and same < 1e-12 and moved > 1e-3,
        "domain-coupling",
        f"{off:.1e}, weights of 1 {same:.1e}, moved {moved:.3f}",
    )

    _, v, _ = linear_residuals(ints, np.zeros((no, nv)), np.zeros((d, d)))

    def solve(s_keep, d_keep):
        """P R(P t) = 0 with the unweighted residual, so the metric is not used."""
        keep = np.concatenate([s_keep.ravel(), d_keep.ravel()])
        idx = np.flatnonzero(keep)
        m = np.zeros((len(idx), len(idx)))
        for c, k in enumerate(idx):
            x = np.zeros(n)
            x[k] = 1.0
            r1, r2, _ = linear_residuals(ints, *unpack(proj @ x), driver=0)
            m[:, c] = np.concatenate([r1.ravel(), r2.ravel()])[idx]
        m += 10 * (np.eye(n) - proj)[np.ix_(idx, idx)]
        x = np.zeros(n)
        x[idx] = np.linalg.solve(m, -np.concatenate([np.zeros(d), v.ravel()])[idx])
        return linear_residuals(ints, *unpack(x))[2]

    def doubles_mask(level):
        m = level.transpose(0, 2, 1, 3).reshape(d, d)
        return np.maximum(
            np.maximum(m, m.T),
            np.maximum(swap_virtuals(m, no, nv), swap_virtuals(m, no, nv).T),
        )

    score = doubles_mask(ccd.rng.random((no, no, nv, nv)))
    score1 = ccd.rng.random((no, nv))
    energies = [
        solve(score1 > c1, score > c2)
        for c1, c2 in ((1.0, 0.9), (0.7, 0.8), (0.4, 0.7), (0.4, 0.5), (-1, -1))
    ]
    steps = np.diff(energies)
    ok = np.all(steps <= 1e-13) and steps.min() < -1e-6
    check(ok, "mask-bound", " ".join(f"{e:.6f}" for e in energies))


if __name__ == "__main__":
    claim_dressing()
    claim_linear_terms()
    claim_linear_part()
    INTS = ints_of_ccd()
    claim_brute_force(INTS)
    claim_ladder_split(INTS)
    claim_variational(INTS)
    if FAILED:
        print("FAILED:", sorted(set(FAILED)))
        sys.exit(1)
    print("all checks passed")
