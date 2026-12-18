#!/usr/bin/env python3
"""Sympy proof that the closed-shell spin-adapted OP-MP3 route equals the
spin-orbital one: the MP3 residual, both W matrices, both channels.

Code under test: crates/ferric-mp2/src/opmp3_closed_shell.rs (residual
`cs_mp3_residual`, rings `ring_terms`, W build `cs_w_channels`). Derivation:
`book/src/10-mp2/11-opmp3.md#opmp3-closed-shell-ri`. Conventions: real
spatial orbitals, (pq|rs) chemist with the 8-fold symmetry, closed shell
(the alpha and beta orbitals are the same), D_ijab = e_i + e_j - e_a - e_b,
T_ijab = c^{alpha beta}_{iJaB} (the opposite-spin block):

  T1 = (ia|jb) / D
  R  = sum_cd (ac|bd) T_ijcd + sum_kl (ik|jl) T_klab + Z_iajb + Z_jbia
  Z_iajb = sum_kc [2(kc|jb) - (kj|bc)] T_ikac - sum_kc (kc|jb) T_ikca
           - sum_kc (ki|bc) T_kjac
  T2 = R / D
  Y^OS_ij = sum_kab T_ikab (ja|kb),  Y^SS_ij = sum_kab (T_ikab - T_ikba) (ja|kb)
  W^OS = 1/4 (Y^OS + Y^OS^T),  W^SS = 1/4 (Y^SS + Y^SS^T)   (each spin)

Spin-orbital reference route (mp3.rs / opmp3.rs conventions):

  t1 = <ij||ab> / D,   R_ijab = 1/2 sum_cd <ab||cd> t_ijcd
        + 1/2 sum_kl <kl||ij> t_klab + P(ij)P(ab) sum_kc <kb||cj> t_ikac
  W_ij = 1/8 sum_kab (t_ikab <jk||ab> + t_jkab <ik||ab>), split by the spin
  of k into SS (k of the spin of i) and OS.

Checks (SYMBOLIC: every spatial integral an independent sympy symbol up to
the 8-fold symmetry, orbital energies fixed rationals, 2 occupied and 2
virtual spatial orbitals, so every identity is an exact polynomial identity):

  C1  the closed-shell residual R equals the spin-orbital residual's
      alpha-beta block element by element, and the alpha-alpha block equals
      R_ijab - R_ijba (the spin-adaptation of the amplitudes carries over).
  C2  W^(2): the closed-shell SS and OS matrices equal the spin-orbital
      k-spin split of Eq. 11a for BOTH spins (alpha and beta identical).
  C3  W^(3) (from T2): the same, so every OP-MP3 model (a function of the
      four matrices per order) is the spin-orbital one.
  C4  traces: Tr over both spins of W^SS and W^OS are the u_mp3 channel
      energies E_aa + E_bb and E_ab, i.e. 2 * 1/2 Tr Y^SS and Tr Y^OS.

Mutations (set OPMP3_CS_MUTATION), each turns the script red:
  ring_no_swap      R keeps Z_iajb but not its partner Z_jbia: C1, C3 and the
                    order-3 C4 fail (C2 holds: W^(2) never sees the residual).
  drop_exchange     the exchange ring - sum_kc (ki|bc) T_kjac is dropped from
                    Z: C1, C3 and the order-3 C4 fail.
  ss_unsymmetrized  Y^SS built from T_ikab alone (no - T_ikba): the SS checks
                    of C2 and C3 and the SS check of C4 fail; C1 holds.

Measured 2026-12-17 (2.5 s, 31 integral symbols): the unmutated run exits 0;
each mutation exits 1 with exactly the checks listed above red.

The book cites the checks by the labels "(claim C1)" ... "(claim C4)".
Exit code 0 iff every check passes; "all identities hold" is printed then.
"""

from __future__ import annotations

import itertools
import os
import sys

import sympy as sp

MUTATION = os.environ.get("OPMP3_CS_MUTATION", "")
if MUTATION not in ("", "ring_no_swap", "drop_exchange", "ss_unsymmetrized"):
    sys.exit(f"unknown OPMP3_CS_MUTATION {MUTATION!r}")

NO, NV = 2, 2
N = NO + NV
EPS = [sp.Rational(-7, 5), sp.Rational(-9, 10), sp.Rational(1, 2), sp.Rational(6, 5)]
OCC = range(NO)
VIR = range(NO, N)

failures = 0


def check(label, ok):
    global failures
    print(f"{'ok  ' if ok else 'FAIL'} {label}")
    if not ok:
        failures += 1


# ------------------------------------------------------------- integrals
_SYM: dict = {}


def g(p, q, r, s):
    """(pq|rs) with the 8-fold symmetry of real orbitals."""
    a, b = tuple(sorted((p, q))), tuple(sorted((r, s)))
    k = tuple(sorted((a, b)))
    if k not in _SYM:
        _SYM[k] = sp.Symbol("g_%d%d%d%d" % (k[0] + k[1]))
    return _SYM[k]


def den(i, j, a, b):
    return EPS[i] + EPS[j] - EPS[a] - EPS[b]


def zero(expr):
    return sp.expand(expr) == 0


# ------------------------------------------------- closed-shell route (code)
def cs_t1():
    return {
        (i, j, a, b): g(i, a, j, b) / den(i, j, a, b)
        for i, j in itertools.product(OCC, repeat=2)
        for a, b in itertools.product(VIR, repeat=2)
    }


def cs_residual(t):
    def z(i, a, j, b):
        v = 0
        for k in OCC:
            for c in VIR:
                v += (2 * g(k, c, j, b) - g(k, j, b, c)) * t[i, k, a, c]
                v -= g(k, c, j, b) * t[i, k, c, a]
                if MUTATION != "drop_exchange":
                    v -= g(k, i, b, c) * t[k, j, a, c]
        return v

    r = {}
    for i, j in itertools.product(OCC, repeat=2):
        for a, b in itertools.product(VIR, repeat=2):
            v = sum(g(a, c, b, d) * t[i, j, c, d] for c in VIR for d in VIR)
            v += sum(g(i, k, j, l) * t[k, l, a, b] for k in OCC for l in OCC)
            v += z(i, a, j, b)
            if MUTATION != "ring_no_swap":
                v += z(j, b, i, a)
            r[i, j, a, b] = v
    return r


def cs_w(t):
    """(W^SS, W^OS) of one spin, as dicts over (i, j)."""
    y_os, y_ss = {}, {}
    for i, j in itertools.product(OCC, repeat=2):
        os_, ss = 0, 0
        for k in OCC:
            for a, b in itertools.product(VIR, repeat=2):
                kk = g(j, a, k, b)
                os_ += t[i, k, a, b] * kk
                anti = t[i, k, a, b] - (
                    0 if MUTATION == "ss_unsymmetrized" else t[i, k, b, a]
                )
                ss += anti * kk
        y_os[i, j], y_ss[i, j] = os_, ss
    sym = lambda y: {(i, j): (y[i, j] + y[j, i]) / 4 for i, j in y}  # noqa: E731
    return sym(y_ss), sym(y_os), y_ss, y_os


# ---------------------------------------------- spin-orbital reference route
SO_OCC = [(s, p) for s in (0, 1) for p in OCC]
SO_VIR = [(s, p) for s in (0, 1) for p in VIR]


def phys(P, Q, R, S):
    """<PQ||RS> on spin orbitals (spin, spatial)."""
    v = 0
    if P[0] == R[0] and Q[0] == S[0]:
        v += g(P[1], R[1], Q[1], S[1])
    if P[0] == S[0] and Q[0] == R[0]:
        v -= g(P[1], S[1], Q[1], R[1])
    return v


def so_den(i, j, a, b):
    return den(i[1], j[1], a[1], b[1])


def so_t1():
    return {
        (i, j, a, b): phys(i, j, a, b) / so_den(i, j, a, b)
        for i, j in itertools.product(SO_OCC, repeat=2)
        for a, b in itertools.product(SO_VIR, repeat=2)
    }


def so_residual(t):
    def x(i, j, a, b):
        return sum(phys(k, b, c, j) * t[i, k, a, c] for k in SO_OCC for c in SO_VIR)

    r = {}
    for i, j in itertools.product(SO_OCC, repeat=2):
        for a, b in itertools.product(SO_VIR, repeat=2):
            v = sp.Rational(1, 2) * sum(
                phys(a, b, c, d) * t[i, j, c, d] for c in SO_VIR for d in SO_VIR
            )
            v += sp.Rational(1, 2) * sum(
                phys(k, l, i, j) * t[k, l, a, b] for k in SO_OCC for l in SO_OCC
            )
            v += x(i, j, a, b) - x(j, i, a, b) - x(i, j, b, a) + x(j, i, b, a)
            r[i, j, a, b] = v
    return r


def so_w(t, spin):
    """(W^SS, W^OS) of spin `spin` from Eq. 11a split by the spin of k."""
    out = []
    for kspin in (spin, 1 - spin):
        w = {}
        for i, j in itertools.product(OCC, repeat=2):
            I, J = (spin, i), (spin, j)
            v = 0
            for k in OCC:
                K = (kspin, k)
                for A, B in itertools.product(SO_VIR, repeat=2):
                    v += t[I, K, A, B] * phys(J, K, A, B) + t[J, K, A, B] * phys(
                        I, K, A, B
                    )
            w[i, j] = v / 8
        out.append(w)
    return out[0], out[1]


def same(d1, d2):
    return all(zero(d1[k] - d2[k]) for k in d1)


# ------------------------------------------------------------------ checks
t1, t1_so = cs_t1(), so_t1()
r, r_so = cs_residual(t1), so_residual(t1_so)
A, B = 0, 1
c1_ab = all(
    zero(r[i, j, a, b] - r_so[(A, i), (B, j), (A, a), (B, b)])
    for i, j in itertools.product(OCC, repeat=2)
    for a, b in itertools.product(VIR, repeat=2)
)
c1_aa = all(
    zero(r[i, j, a, b] - r[i, j, b, a] - r_so[(A, i), (A, j), (A, a), (A, b)])
    for i, j in itertools.product(OCC, repeat=2)
    for a, b in itertools.product(VIR, repeat=2)
)
check("C1 closed-shell residual == spin-orbital alpha-beta block (claim C1)", c1_ab)
check("C1 R_ijab - R_ijba == spin-orbital alpha-alpha block", c1_aa)

t2 = {k: v / den(*k) for k, v in r.items()}
t2_so = {k: v / so_den(*k) for k, v in r_so.items()}

for order, (tc, ts) in ((2, (t1, t1_so)), (3, (t2, t2_so))):
    ss, os_, y_ss, y_os = cs_w(tc)
    claim = "C2" if order == 2 else "C3"
    for spin, name in ((A, "alpha"), (B, "beta")):
        ss_so, os_so = so_w(ts, spin)
        check(
            f"{claim} W^({order}) SS {name} == spin-orbital k-in-sigma part (claim {claim})",
            same(ss, ss_so),
        )
        check(
            f"{claim} W^({order}) OS {name} == spin-orbital k-in-sigma-bar part",
            same(os_, os_so),
        )
    # C4: channel energies (u_mp3 conventions) from the spin-orbital route.
    e_aa = (
        sum(tc_v * phys(*k) for k, tc_v in ts.items() if all(x[0] == A for x in k)) / 4
    )
    e_ab = sum(
        ts[(A, i), (B, j), (A, a), (B, b)] * g(i, a, j, b)
        for i, j in itertools.product(OCC, repeat=2)
        for a, b in itertools.product(VIR, repeat=2)
    )
    tr_ss = sum(y_ss[i, i] for i in OCC) / 2
    tr_os = sum(y_os[i, i] for i in OCC)
    check(
        f"C4 order {order}: 1/2 Tr Y^SS == E_aa (= E_bb) (claim C4)", zero(tr_ss - e_aa)
    )
    check(f"C4 order {order}: Tr Y^OS == E_ab", zero(tr_os - e_ab))

print(f"{len(_SYM)} independent integral symbols; mutation {MUTATION or 'none'}")
if failures:
    print(f"{failures} check(s) failed")
    sys.exit(1)
print("all identities hold")
