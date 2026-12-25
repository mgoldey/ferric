#!/usr/bin/env python3
"""The per-spin factorization of the UCCSD residual (ferric-cc/src/u_ccsd.rs update_amps).

Derivation and notation: `book/src/16-coupled-cluster/08-uccsd.md#uccsd-update-amps`.

The reference is the spin-orbital CCSD residual of Stanton, Gauss, Watts and
Bartlett in the form of `ferric-cc/src/ccsd.rs::ccsd`, which
scripts/cc_ccsd_eom_brute_force_sympy.py proves against e^-T H e^T in
determinant space. It is evaluated on the alpha-then-beta spin-orbital expansion
of the same amplitudes and RI factors and has no spin bookkeeping.

Every comparison is an identity between two polynomials in the amplitudes and
the RI factors, evaluated at random INTEGER points. All coefficients are
dyadic (1, 1/2, 1/4), so float64 arithmetic is exact here and the checks demand
equality to the bit, not to a tolerance. A wrong term would have to vanish on
every element of a block at a random point to go unseen.
`exact-arithmetic` checks that no number is near 2^53.

Checks:
  tau-split        (sympy) (1/2) tau_ij W_abef + (1/2) tau_mn W_mnij: the two quarter
                   tau <mn||ef> tau terms merge into one half in W_mnij, which
                   leaves a bare <ab||ef> in the particle ladder.
  ring-factors     (sympy) The code's antisymmetrizer of 1/2 (2 X) is P(ij)P(ab) X.
  f-blocks         F_mi, F_ae, F_me per spin = the spin-orbital blocks.
  w-blocks         the six rings wovvo, wOVVO, woVvO, woVVo, wOvVo, wOvvO =
                   the spin-orbital W_mbej on the six allowed spin patterns.
  hole-operand     strict_hole_operand over m<n, i<j = the merged W_mnij; the
                   mixed-spin operand likewise.
  t1-residual      u1a, u1b = r_i^a on the alpha and beta blocks.
  t2-residual      u2aa, u2ab, u2bb = r_ij^ab on the three blocks.
  spin-forbidden   the reference residual is zero on every other spin pattern.
  closed-shell     equal spaces and t2aa = t2ab - t2ab(a<->b) give u1a = u1b and
                   u2aa = u2ab - u2ab(a<->b).

Mutations (each turns the named check red):
  the sign of 1/2 t2ab <mn||ef> in woVvO                       [w-blocks]
  the opposite-spin ring of u2aa halved                        [t2-residual]
  strict_hole_operand's 1/2 tau (me|nf) -> 1/4                 [hole-operand]
  the -1/2 t1 F_me shift of F_vv dropped                       [t2-residual]
  the t1 t1 weight of tau-tilde 1/2 -> 1                       [f-blocks]
  the merged hole operand at 1/4 in the symbolic step          [tau-split]

Run: python3 scripts/cc_uccsd_update_amps_sympy.py
"""

import itertools
import sys

import numpy as np
import sympy as sp

FAILED = []
BIG = [0.0]


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILED.append(name)


def ein(spec, *ops):
    out = np.einsum(spec, *ops, optimize=True)
    BIG[0] = max(BIG[0], float(np.abs(out).max(initial=0.0)))
    return out


# ------------------------------------------------------------- symbolic steps
def symbolic(merged=sp.Rational(1, 2)):
    # One hole pair and one particle pair, unrestricted sums: tau_1 is the
    # amplitude that carries (i, j), tau_2 the one that carries (a, b).
    t1, t2, v, pp, hh = sp.symbols("tau_ij tau_ab v_mnef pp_abef hh_mnij")
    half, quarter = sp.Rational(1, 2), sp.Rational(1, 4)
    textbook = half * t2 * (hh + quarter * t1 * v) + half * t1 * (pp + quarter * t2 * v)
    coded = half * t2 * (hh + merged * t1 * v) + half * t1 * pp
    check(
        "tau-split",
        sp.expand(textbook - coded) == 0,
        "1/2 * 1/4 + 1/2 * 1/4 = 1/2 * 1/2",
    )
    # X_ijab for generic i, j, a, b: the antisymmetrizer of the code on 1/2 (2 X).
    x = sp.Function("X")
    i, j, a, b = sp.symbols("i j a b")

    def asym(f):
        return f(i, j, a, b) - f(i, j, b, a) - f(j, i, a, b) + f(j, i, b, a)

    want = x(i, j, a, b) - x(j, i, a, b) - x(i, j, b, a) + x(j, i, b, a)
    check(
        "ring-factors",
        sp.expand(asym(lambda p, q, r, s: half * 2 * x(p, q, r, s)) - want) == 0,
        "asym(1/2 * 2X) = P(ij)P(ab) X",
    )


# ------------------------------------------------------------- the inputs
A, B = 0, 1
RNG = np.random.default_rng(20261224)


def inputs(no, nv, naux=5, same=False):
    b = []
    for s in (A, B):
        n = no[s] + nv[s]
        x = RNG.integers(-1, 2, (naux, n, n)).astype(float)
        b.append(np.triu(x) + np.triu(x, 1).transpose(0, 2, 1))
    t1 = [RNG.integers(-2, 3, (no[s], nv[s])).astype(float) for s in (A, B)]

    def anti(o, v):
        x = RNG.integers(-1, 2, (o, o, v, v)).astype(float)
        x = x - x.transpose(1, 0, 2, 3)
        return x - x.transpose(0, 1, 3, 2)

    tab = RNG.integers(-2, 3, (no[A], no[B], nv[A], nv[B])).astype(float)
    taa, tbb = anti(no[A], nv[A]), anti(no[B], nv[B])
    if same:
        b[B], t1[B] = b[A], t1[A]
        tab = tab + tab.transpose(1, 0, 3, 2)
        taa = tbb = tab - tab.transpose(0, 1, 3, 2)
    return b, t1, (taa, tab, tbb)


# ------------------------------------------------------------- the reference
class SpinOrbital:
    """ccsd.rs: Stanton-Gauss intermediates and residuals (f_ia = 0, no f_pp)."""

    def __init__(self, no, nv, b, t1, t2):
        taa, tab, tbb = t2
        (oa, ob), (va, vb) = no, nv
        self.no, self.nv = no, nv
        orb = [(A, p) for p in range(oa)] + [(B, p) for p in range(ob)]
        orb += [(A, oa + p) for p in range(va)] + [(B, ob + p) for p in range(vb)]
        n, o = len(orb), oa + ob
        f = np.zeros((b[A].shape[0], n, n))
        for p, (s, ip) in enumerate(orb):
            for q, (r, iq) in enumerate(orb):
                if s == r:
                    f[:, p, q] = b[s][:, ip, iq]
        chem = np.einsum("Ppq,Prs->pqrs", f, f)
        g = chem.transpose(0, 2, 1, 3) - chem.transpose(0, 2, 3, 1)
        t = np.zeros((o, va + vb))
        t[:oa, :va], t[oa:, va:] = t1
        tt = np.zeros((o, o, va + vb, va + vb))
        tt[:oa, :oa, :va, :va], tt[oa:, oa:, va:, va:] = taa, tbb
        tt[:oa, oa:, :va, va:] = tab
        tt[oa:, :oa, va:, :va] = tab.transpose(1, 0, 3, 2)
        tt[:oa, oa:, va:, :va] = -tab.transpose(0, 1, 3, 2)
        tt[oa:, :oa, :va, va:] = -tab.transpose(1, 0, 2, 3)
        self.o, self.v = slice(0, o), slice(o, n)
        self.build(g, t, tt)

    def build(self, g, t1, t2):
        o, v = self.o, self.v
        oovv, ovvv, ooov = g[o, o, v, v], g[o, v, v, v], g[o, o, o, v]
        ovvo, ooov_ = g[o, v, v, o], g[o, o, v, o]
        tt = ein("ia,jb->ijab", t1, t1)
        tau = t2 + tt - tt.transpose(1, 0, 2, 3)
        til = t2 + 0.5 * (tt - tt.transpose(1, 0, 2, 3))
        fae = ein("mf,mafe->ae", t1, ovvv) - 0.5 * ein("mnaf,mnef->ae", til, oovv)
        fmi = ein("ne,mnie->mi", t1, ooov) + 0.5 * ein("inef,mnef->mi", til, oovv)
        fme = ein("nf,mnef->me", t1, oovv)
        x = ein("je,mnie->mnij", t1, ooov)
        self.w_oooo_1 = g[o, o, o, o] + x - x.transpose(0, 1, 3, 2)
        tvt = ein("ijef,mnef->mnij", tau, oovv)
        wmnij = self.w_oooo_1 + 0.25 * tvt
        self.w_oooo_merged = self.w_oooo_1 + 0.5 * tvt
        y = ein("mb,amef->abef", t1, g[v, o, v, v])
        wabef = g[v, v, v, v] - y + y.transpose(1, 0, 2, 3)
        wabef = wabef + 0.25 * ein("mnab,mnef->abef", tau, oovv)
        wmbej = ovvo + ein("jf,mbef->mbej", t1, ovvv) - ein("nb,mnej->mbej", t1, ooov_)
        wmbej = wmbej - 0.5 * ein("jnfb,mnef->mbej", t2, oovv)
        wmbej = wmbej - ein("jf,nb,mnef->mbej", t1, t1, oovv)
        self.fae, self.fmi, self.fme, self.wmbej = fae, fmi, fme, wmbej

        r1 = ein("ie,ae->ia", t1, fae) - ein("ma,mi->ia", t1, fmi)
        r1 = r1 + ein("imae,me->ia", t2, fme) - ein("nf,naif->ia", t1, g[o, v, o, v])
        r1 = r1 - 0.5 * ein("imef,maef->ia", t2, ovvv)
        self.r1 = r1 - 0.5 * ein("mnae,nmei->ia", t2, ooov_)

        def p_ij(z):
            return z - z.transpose(1, 0, 2, 3)

        def p_ab(z):
            return z - z.transpose(0, 1, 3, 2)

        fb = fae - 0.5 * ein("mb,me->be", t1, fme)
        fj = fmi + 0.5 * ein("je,me->mj", t1, fme)
        r2 = oovv + p_ab(ein("ijae,be->ijab", t2, fb))
        r2 = r2 - p_ij(ein("imab,mj->ijab", t2, fj))
        r2 = r2 + 0.5 * ein("mnab,mnij->ijab", tau, wmnij)
        r2 = r2 + 0.5 * ein("ijef,abef->ijab", tau, wabef)
        ring = ein("imae,mbej->ijab", t2, wmbej) - ein("ie,ma,mbej->ijab", t1, t1, ovvo)
        r2 = r2 + p_ij(p_ab(ring)) + p_ij(ein("ie,abej->ijab", t1, g[v, v, v, o]))
        self.r2 = r2 - p_ab(ein("ma,mbij->ijab", t1, g[o, v, o, o]))

    def cut(self, x, kinds, spins):
        """The block of `x` with `kinds` ("o"/"v" per axis) at `spins`."""
        idx = []
        for k, s in zip(kinds, spins):
            na, nb = self.no if k == "o" else self.nv
            idx.append(slice(0, na) if s == "a" else slice(na, na + nb))
        return x[tuple(idx)]


# ------------------------------------------------------------- the code
def tau_aa(t2, t1, fac):
    x = ein("ia,jb->ijab", t1, t1)
    y = x - x.transpose(1, 0, 2, 3)
    y = y - y.transpose(0, 1, 3, 2)
    return t2 + fac * 0.5 * y


def tau_ab(t2, t1a, t1b, fac):
    return t2 + fac * ein("ia,jb->ijab", t1a, t1b)


def sweep(s, last, third, pairs, triples):
    """pair_rows.rs sweep: the four contractions of S[a,k,d,c] = (kd|ac)."""
    return (
        ein("akdc,ic->akdi", s, last),
        ein("akdc,id->akci", s, third),
        ein("akdc,pqdc->akpq", s, pairs),
        ein("akdc,ikdc->ai", s, triples),
    )


def strict_hole_operand(oooo, ovoo, ovov, t1, tau, ladder=0.5):
    w = ein("je,nemi->mnij", t1, ovoo)
    w = w - w.transpose(0, 1, 3, 2)
    w = w + oooo.transpose(0, 2, 1, 3) + ladder * ein("ijef,menf->mnij", tau, ovov)
    w = w - w.transpose(0, 1, 3, 2)
    return 0.5 * (w - w.transpose(1, 0, 2, 3))  # used at m < n, i < j only


def trace(x):
    return np.einsum("akck->ac", x)


def update_amps(no, b, t1, t2):
    (t1a, t1b), (t2aa, t2ab, t2bb) = t1, t2
    oo = [b[s][:, : no[s], : no[s]] for s in (A, B)]
    ov = [b[s][:, : no[s], no[s] :] for s in (A, B)]
    vv = [b[s][:, no[s] :, no[s] :] for s in (A, B)]

    def chem(x, y):
        return np.einsum("Ppq,Prs->pqrs", x, y)

    tauaa, taubb = tau_aa(t2aa, t1a, 1.0), tau_aa(t2bb, t1b, 1.0)
    tauab = tau_ab(t2ab, t1a, t1b, 1.0)

    # --- S[a,m,f,e] = (mf|ae): same_spin_sweep and the two mixed sweeps ---
    def same_sweep(s, t1s, t2s, taus):
        x = chem(ov[s], vv[s]).transpose(2, 0, 1, 3)
        last, third, pairs, triples = sweep(x, t1s, t1s, taus, t2s)
        fvv = trace(third) - trace(last)
        w = last.transpose(1, 0, 2, 3) - third.transpose(1, 0, 2, 3)
        u2 = last.transpose(3, 1, 0, 2) - last.transpose(3, 1, 2, 0)
        return fvv, w, -triples.T, u2 - ein("bmij,ma->ijab", pairs, t1s)

    fvva, wovvo, u1a, u2aa = same_sweep(A, t1a, t2aa, tauaa)
    fvvb, wOVVO, u1b, u2bb = same_sweep(B, t1b, t2bb, taubb)
    x = chem(ov[A], vv[B]).transpose(2, 0, 1, 3)  # S[B,m,f,E] = (mf|BE)
    last, third, pairs, triples = sweep(x, t1b, t1a, tauab, t2ab.transpose(1, 0, 2, 3))
    fvvb = fvvb + trace(third)
    woVvO, woVVo = last.transpose(1, 0, 2, 3), -third.transpose(1, 0, 2, 3)
    u1b = u1b + triples.T
    u2ab = last.transpose(1, 3, 2, 0) - ein("BmiJ,ma->iJaB", pairs, t1a)
    x = chem(ov[B], vv[A]).transpose(2, 0, 1, 3)  # S[a,M,F,e] = (MF|ae)
    flip = (0, 1, 3, 2)
    last, third, pairs, triples = sweep(
        x, t1a, t1b, tauab.transpose(flip), t2ab.transpose(flip)
    )
    fvva = fvva + trace(third)
    wOvVo, wOvvO = last.transpose(1, 0, 2, 3), -third.transpose(1, 0, 2, 3)
    u1a = u1a + triples.T
    u2ab = u2ab + last.transpose(3, 1, 0, 2) - ein("bMiJ,MA->iJbA", pairs, t1b)

    # --- (ov|oo), (ov|ov) of one spin ---
    def same_blocks(s, t1s, t2s, half=0.5):
        ovoo, ovov = chem(ov[s], oo[s]), chem(ov[s], ov[s])
        ovoo = ovoo - ovoo.transpose(2, 1, 0, 3)
        ovov = ovov - ovov.transpose(0, 3, 2, 1)
        til = tau_aa(t2s, t1s, half)
        foo = ein("ne,nemi->mi", t1s, ovoo) + 0.5 * ein("inef,menf->mi", til, ovov)
        w = ein("nb,nemj->mbej", t1s, ovoo) - 0.5 * ein("jnfb,menf->mbej", t2s, ovov)
        w = w - ein("nb,mnej->mbej", t1s, ein("jf,menf->mnej", t1s, ovov))
        return (
            foo,
            -0.5 * ein("mnaf,menf->ae", til, ovov),
            ein("nf,menf->me", t1s, ovov),
            w,
            0.5 * ein("mnae,meni->ia", t2s, ovoo),
            0.5 * ovov.transpose(0, 2, 1, 3),
            ovov,
        )

    fooa, dv, fova, dw, du1, du2, ovov = same_blocks(A, t1a, t2aa)
    fvva, wovvo, u1a, u2aa = fvva + dv, wovvo + dw, u1a + du1, u2aa + du2
    woVvO = woVvO + 0.5 * ein("nJfB,menf->mBeJ", t2ab, ovov)
    foob, dv, fovb, dw, du1, du2, ovov = same_blocks(B, t1b, t2bb)
    fvvb, wOVVO, u1b, u2bb = fvvb + dv, wOVVO + dw, u1b + du1, u2bb + du2
    wOvVo = wOvVo + 0.5 * ein("jNbF,MENF->MbEj", t2ab, ovov)

    # --- (OV|oo), (ov|OO) and the mixed hole ladder ---
    ba, ab = chem(ov[B], oo[A]), chem(ov[A], oo[B])  # (IA|jk), (ia|JK)
    fooa = fooa + ein("NE,NEmi->mi", t1b, ba)
    u1a = u1a - ein("nMaE,MEni->ia", t2ab, ba)
    wOvVo = wOvVo - ein("nb,MEnj->MbEj", t1a, ba)
    woVVo = woVVo + ein("NB,NEmj->mBEj", t1b, ba)
    foob = foob + ein("ne,neMI->MI", t1a, ab)
    u1b = u1b - ein("mNeA,meNI->IA", t2ab, ab)
    woVvO = woVvO - ein("NB,meNJ->mBeJ", t1b, ab)
    wOvvO = wOvvO + ein("nb,neMJ->MbeJ", t1a, ab)
    x = chem(ov[A], ov[B])  # (ia|JB)
    w_ab = ein("JE,NEmi->mNiJ", t1b, ba) + ein("je,neMI->nMjI", t1a, ab)
    w_ab = w_ab + chem(oo[A], oo[B]).transpose(0, 2, 1, 3)
    w_ab = w_ab + ein("iJeF,meNF->mNiJ", tauab, x)
    u2ab = u2ab + ein("klij,klab->ijab", w_ab, tauab)

    til = tau_ab(t2ab, t1a, t1b, 0.5)
    fvva = fvva - ein("mNaF,meNF->ae", til, x)
    fvvb = fvvb - ein("nMfA,nfME->AE", til, x)
    fooa = fooa + ein("iNeF,meNF->mi", til, x)
    foob = foob + ein("nIfE,nfME->MI", til, x)
    fova = fova + ein("NF,meNF->me", t1b, x)
    fovb = fovb + ein("nf,nfME->ME", t1a, x)
    u2ab = u2ab + x.transpose(0, 2, 1, 3)
    wovvo = wovvo + 0.5 * ein("jNbF,meNF->mbej", t2ab, x)
    wOVVO = wOVVO + 0.5 * ein("nJfB,nfME->MBEJ", t2ab, x)
    wOvVo = wOvVo - 0.5 * ein("jnfb,nfME->MbEj", t2aa, x)
    woVvO = woVvO - 0.5 * ein("JNFB,meNF->mBeJ", t2bb, x)
    woVVo = woVVo + 0.5 * ein("jNfB,mfNE->mBEj", t2ab, x)
    wOvvO = wOvvO + 0.5 * ein("nJbF,neMF->MbeJ", t2ab, x)
    abab, baba = ein("JF,meNF->mNeJ", t1b, x), ein("jf,nfME->MnEj", t1a, x)
    woVvO = woVvO - ein("NB,mNeJ->mBeJ", t1b, abab)
    wOvVo = wOvVo - ein("nb,MnEj->MbEj", t1a, baba)
    woVVo = woVVo + ein("NB,NmEj->mBEj", t1b, baba)
    wOvvO = wOvvO + ein("nb,nMeJ->MbeJ", t1a, abab)

    # --- T1 from the F intermediates ---
    u1a = u1a + ein("ie,ae->ia", t1a, fvva) - ein("ma,mi->ia", t1a, fooa)
    u1a = u1a - ein("imea,me->ia", t2aa, fova) + ein("iMaE,ME->ia", t2ab, fovb)
    u1b = u1b + ein("ie,ae->ia", t1b, fvvb) - ein("ma,mi->ia", t1b, foob)
    u1b = u1b - ein("imea,me->ia", t2bb, fovb) + ein("mIeA,me->IA", t2ab, fova)

    # --- (oo|vv), (ov|vo): the bare part of W and the t1 t1 rings ---
    def bare(s, t1s):
        oovv, ovov = chem(oo[s], vv[s]), chem(ov[s], ov[s])
        w = ovov.transpose(0, 3, 1, 2) - oovv.transpose(0, 2, 3, 1)
        d = oovv - ovov.transpose(0, 2, 3, 1)
        tmp = ein("ie,mjbe->mbij", t1s, d)
        u1 = -ein("nf,niaf->ia", t1s, d)
        return w, u1, 2.0 * ein("ma,mbij->ijab", t1s, tmp)

    dw, du1, du2 = bare(A, t1a)
    wovvo, u1a, u2aa = wovvo + dw, u1a + du1, u2aa + du2
    dw, du1, du2 = bare(B, t1b)
    wOVVO, u1b, u2bb = wOVVO + dw, u1b + du1, u2bb + du2
    oo_vv = chem(oo[A], vv[B])  # (ij|AB)
    woVVo = woVVo - oo_vv.transpose(0, 2, 3, 1)
    woVvO = woVvO + x.transpose(0, 3, 1, 2)
    u1b = u1b + ein("nf,nfIA->IA", t1a, x)
    tmp = ein("ie,meJB->mBiJ", t1a, x) + ein("IE,mjBE->mBjI", t1b, oo_vv)
    u2ab = u2ab - ein("ma,mBiJ->iJaB", t1a, tmp)
    oo_vv = chem(oo[B], vv[A])  # (IJ|ab)
    wOvvO = wOvvO - oo_vv.transpose(0, 2, 3, 1)
    wOvVo = wOvVo + x.transpose(2, 1, 3, 0)
    u1a = u1a + ein("NF,iaNF->ia", t1b, x)
    tmp = ein("IE,jbME->MbIj", t1b, x) + ein("ie,MJbe->MbJi", t1a, oo_vv)
    u2ab = u2ab - ein("MA,MbIj->jIbA", t1b, tmp)

    # --- ladders: pp over c < d, hh over m < n, both of the full tau ---
    def same_ladder(s, t1s, taus):
        v4 = chem(vv[s], vv[s]).transpose(0, 2, 1, 3)  # (ac|bd) at [a,b,c,d]
        v4 = v4 - v4.transpose(0, 1, 3, 2)
        up = np.triu(np.ones((taus.shape[2],) * 2), 1)
        z = ein("abcd,cd,ijcd->ijab", v4, up, taus)
        op = strict_hole_operand(
            chem(oo[s], oo[s]), chem(ov[s], oo[s]), chem(ov[s], ov[s]), t1s, taus
        )
        up = np.triu(np.ones((taus.shape[0],) * 2), 1)
        return z + ein("mnij,mn,mnab->ijab", op, up, taus), op

    z_aa, op_a = same_ladder(A, t1a, tauaa)
    z_bb, op_b = same_ladder(B, t1b, taubb)
    u2ab = u2ab + ein("acbd,ijcd->ijab", chem(vv[A], vv[B]), tauab)

    # --- rings ---
    u2aa = u2aa + 2.0 * ein("imae,mbej->ijab", t2aa, wovvo)
    u2aa = u2aa + 2.0 * ein("iMaE,MbEj->ijab", t2ab, wOvVo)
    u2bb = u2bb + 2.0 * ein("imae,mbej->ijab", t2bb, wOVVO)
    u2bb = u2bb + 2.0 * ein("mIeA,mBeJ->IJAB", t2ab, woVvO)
    u2ab = u2ab + ein("imae,mBeJ->iJaB", t2aa, woVvO)
    u2ab = u2ab + ein("iMaE,MBEJ->iJaB", t2ab, wOVVO)
    u2ab = u2ab + ein("iMeA,MbeJ->iJbA", t2ab, wOvvO)
    u2ab = u2ab + ein("IMAE,MbEj->jIbA", t2bb, wOvVo)
    u2ab = u2ab + ein("mIeA,mbej->jIbA", t2ab, wovvo)
    u2ab = u2ab + ein("mIaE,mBEj->jIaB", t2ab, woVVo)

    # --- F_vv, F_oo on T2 ---
    fa = fvva - 0.5 * ein("mb,me->be", t1a, fova)
    fb = fvvb - 0.5 * ein("mb,me->be", t1b, fovb)
    u2aa = u2aa + ein("ijae,be->ijab", t2aa, fa)
    u2bb = u2bb + ein("ijae,be->ijab", t2bb, fb)
    u2ab = u2ab + ein("iJaE,BE->iJaB", t2ab, fb) + ein("iJeA,be->iJbA", t2ab, fa)
    fa = fooa + 0.5 * ein("je,me->mj", t1a, fova)
    fb = foob + 0.5 * ein("je,me->mj", t1b, fovb)
    u2aa = u2aa - ein("imab,mj->ijab", t2aa, fa)
    u2bb = u2bb - ein("imab,mj->ijab", t2bb, fb)
    u2ab = u2ab - ein("iMaB,MJ->iJaB", t2ab, fb) - ein("mIaB,mj->jIaB", t2ab, fa)

    # --- t1 (ov|oo) ---
    for s, t1s in ((A, t1a), (B, t1b)):
        ovoo = chem(ov[s], oo[s])
        d = ein("ma,jbim->ijab", t1s, ovoo - ovoo.transpose(2, 1, 0, 3))
        if s == A:
            u2aa = u2aa - d
        else:
            u2bb = u2bb - d
    u2ab = u2ab - ein("ma,JBim->iJaB", t1a, ba) - ein("MA,ibJM->iJbA", t1b, ab)

    def asym(z):
        z = z - z.transpose(0, 1, 3, 2)
        return z - z.transpose(1, 0, 2, 3)

    mid = {
        "fmi": (fooa, foob),
        "fae": (fvva, fvvb),
        "fme": (fova, fovb),
        "w": (wovvo, wOVVO, woVvO, woVVo, wOvVo, wOvvO),
        "hh": (op_a, op_b, w_ab),
    }
    u2 = (asym(0.5 * u2aa) + z_aa, u2ab, asym(0.5 * u2bb) + z_bb)
    return (u1a, u1b), u2, mid


# ------------------------------------------------------------- the comparison
W_SPINS = ("aaaa", "bbbb", "abab", "abba", "baba", "baab")


def largest(pairs):
    return max(float(np.abs(x - y).max(initial=0.0)) for x, y in pairs)


def compare():
    no, nv = [3, 2], [2, 3]
    b, t1, t2 = inputs(no, nv)
    ref = SpinOrbital(no, nv, b, t1, t2)
    u1, u2, mid = update_amps(no, b, t1, t2)
    cut = ref.cut
    pairs = [
        (mid[k][i], cut(getattr(ref, k), kinds, s * 2))
        for k, kinds in (("fmi", "oo"), ("fae", "vv"), ("fme", "ov"))
        for i, s in enumerate("ab")
    ]
    check("f-blocks", largest(pairs) == 0.0, f"six blocks, max |d| {largest(pairs)}")
    # W_mbej with m, e of one electron and b, j of the other, or m, j / b, e.
    pairs = [(w, cut(ref.wmbej, "ovvo", s)) for w, s in zip(mid["w"], W_SPINS)]
    big = min(float(np.abs(w).max()) for w in mid["w"])
    check(
        "w-blocks",
        largest(pairs) == 0.0 and big > 0.0,
        f"six blocks, max |d| {largest(pairs)}, smallest block {big:.0f}",
    )
    hh = ref.w_oooo_merged
    pairs = [(mid["hh"][i], cut(hh, "oooo", s * 4)) for i, s in enumerate("ab")]
    pairs.append((mid["hh"][2], cut(hh, "oooo", "abab")))
    check("hole-operand", largest(pairs) == 0.0, f"max |d| {largest(pairs)}")
    pairs = [(u, cut(ref.r1, "ov", s * 2)) for u, s in zip(u1, "ab")]
    check("t1-residual", largest(pairs) == 0.0, f"max |d| {largest(pairs)}")
    spins = ("aaaa", "abab", "bbbb")
    pairs = [(u, cut(ref.r2, "oovv", s)) for u, s in zip(u2, spins)]
    size = max(float(np.abs(u).max()) for u in u2)
    check(
        "t2-residual",
        largest(pairs) == 0.0,
        f"max |d| {largest(pairs)} on elements up to {size:.0f}",
    )
    zero = 0.0
    for s in itertools.product("ab", repeat=4):
        if sorted(s[:2]) != sorted(s[2:]):
            zero = max(zero, np.abs(cut(ref.r2, "oovv", s)).max())
    for s in ("ab", "ba"):
        zero = max(zero, np.abs(cut(ref.r1, "ov", s)).max())
    check("spin-forbidden", zero == 0.0, f"max {zero}")

    b, t1, t2 = inputs([2, 2], [3, 3], same=True)
    (ua, ub), (uaa, uab, ubb), _ = update_amps([2, 2], b, t1, t2)
    pairs = [(ua, ub), (uaa, ubb), (uaa, uab - uab.transpose(0, 1, 3, 2))]
    check("closed-shell", largest(pairs) == 0.0, f"max |d| {largest(pairs)}")
    check("exact-arithmetic", BIG[0] < 2.0**45, f"largest number {BIG[0]:.1e}")


symbolic()
compare()
if FAILED:
    print(f"\n{len(FAILED)} check(s) failed: {FAILED}")
    sys.exit(1)
print("\nthe spin-blocked update equals the spin-orbital residual, element by element")
