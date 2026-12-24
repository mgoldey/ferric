#!/usr/bin/env python3
"""Proof that the two RS-GDF options `range_split` and `sr_column_rotation` leave
the fit tensors J2 and J3 unchanged.

Book section: book/src/24-periodic/05-rsgdf.md (#rsgdf-options-equivalence).
Code: crates/ferric-pbc/src/rsgdf/split.rs (SplitPlan::calls, raw_piece),
rsgdf/split/ksplit.rs, sr_rotation.rs and
crates/ferric-integrals/src/contraction_rotation.rs (rotated_row, AoTranspose).

Claims (each prints "(claim X)" and exits nonzero on a mismatch):

  split-algebra     Symbolic. The two kept calls are the pair product without its
        smooth-smooth part. The coded metric form v_LR X*X + v_SR (Xs*X + Xc*Xs) is
        v X*X - v_SR Xc*Xc. The kernel v_SR tends to pi/w^2 at K = 0. For
        lambda <= 1 every moved block has 1/p + 1/alpha >= 1/w^2.

  split-factor      A piece renormalised by libint and scaled by
        f = sqrt(s(piece)/s(parent)) is the piece of the normalised parent; the
        overlap formula of the primitives is symbolic for l = 0, 1, 2.

  split-tensors     On contracted s shells in a triclinic cell, the split J2 and J3
        (two kept calls in real space, moved blocks on the unsplit sphere of radius
        2 w sqrt(ln 1/eps), G = 0 subtraction with the kept charges) equal the
        pure reciprocal sums at q = 0 and q != 0.

  split-lambda      At lambda = 12 the same sphere no longer converges the moved
        blocks: the criterion is needed.

  rotation-map      chi_k = sum_m T_km chi'_m with the coded T, for functions
        normalised as libint does; every rotated column is wholly compact or
        wholly smooth at lambda = 1.

  rotation-tensors  The short-range sums on the rotated shells, back-transformed by
        T (.) T^T, are those on the parent shells, split and unsplit. A weight W
        contracts with them as T^T W T does with the rotated ones.

Planted mistakes in the runner (test_derivation_scripts.py): the full charges in
the three-index G = 0 subtraction, the smooth-smooth pair kept in real space, the
kernel at |G| instead of |G + q|, the piece factor dropped, the rotation row
without the renormalisation.
"""

import itertools
import sys

import numpy as np
import sympy as sp
from scipy.special import erf

FAILURES = []


def check(claim, ok, detail=""):
    tag = "ok" if ok else "FAIL"
    line = f"[{tag}] (claim {claim}){(': ' + detail) if detail else ''}"
    print(line, flush=True)
    if not ok:
        FAILURES.append(claim)


# ----------------------------------------------------------------------------
# Symbolic pieces
# ----------------------------------------------------------------------------


def claim_algebra():
    ic, i_s, jc, js = sp.symbols("ic is jc js")
    calls = (ic + i_s) * jc + ic * js
    ok = sp.expand(calls - ((ic + i_s) * (jc + js) - i_s * js)) == 0
    # the starred symbols are the conjugates; they commute as numbers
    pc, ps, qc, qs, v, vlr = sp.symbols("Pc_ Ps_ Qc Qs v v_LR")
    vsr = v - vlr
    coded = vlr * (pc + ps) * (qc + qs) + vsr * (ps * (qc + qs) + pc * qs)
    ok &= sp.expand(coded - (v * (pc + ps) * (qc + qs) - vsr * pc * qc)) == 0
    k, w = sp.symbols("K omega", positive=True)
    full = 4 * sp.pi / k**2
    ok &= sp.limit(full * (1 - sp.exp(-(k**2) / (4 * w**2))), k, 0) == sp.pi / w**2
    # smooth aux: alpha = lam w^2 u; smooth pair: a = lam w^2 s/2, b = lam w^2 t/2,
    # with 0 < u, s, t <= 1. Write u = 1/(1 + u0) and so on, u0 >= 0.
    lam0, u0, s0, t0, x = sp.symbols("l0 u0 s0 t0 x", nonnegative=True)
    lam = 1 / (1 + lam0)
    other = x + 1  # any positive inverse exponent
    gap = other + (1 + u0) / (lam * w**2) - 1 / w**2
    p = lam * w**2 * (1 / (1 + s0) + 1 / (1 + t0)) / 2
    gap2 = sp.factor(sp.together(1 / p - 1 / w**2))
    ok &= sp.expand(gap * w**2).is_nonnegative is True
    ok &= all(c >= 0 for c in sp.Poly(sp.numer(gap2), lam0, s0, t0).coeffs())
    check("split-algebra", bool(ok), "calls, metric grouping, K -> 0 limit, criterion")


def prim_overlap(ll, a, b):
    """Overlap of two unit-normalised primitives (contraction_norm2)."""
    return (2 * np.sqrt(a * b) / (a + b)) ** (ll + 1.5)


def norm2(ll, exps, coefs):
    e, c = np.asarray(exps), np.asarray(coefs)
    return float(c @ prim_overlap(ll, e[:, None], e[None, :]) @ c)


def libint(ll, exps, coefs):
    """libint's shell: the contraction rescaled to unit self-overlap."""
    return np.asarray(coefs) / np.sqrt(norm2(ll, exps, coefs))


def piece(ll, exps, coefs, keep):
    """raw_piece: (exponents, libint coefficients times f)."""
    keep = np.asarray(keep) & (np.asarray(coefs) != 0)
    e, c = np.asarray(exps)[keep], np.asarray(coefs)[keep]
    if not len(e):
        return e, c
    f = np.sqrt(norm2(ll, e, c) / norm2(ll, exps, coefs))
    return e, f * libint(ll, e, c)


def claim_factor():
    a, b, r = sp.symbols("a b r", positive=True)
    ok = True
    for ll in range(3):

        def radial(e, f, ll=ll):
            return sp.integrate(
                r ** (2 * ll + 2) * sp.exp(-(e + f) * r**2), (r, 0, sp.oo)
            )

        s = radial(a, b) / sp.sqrt(radial(a, a) * radial(b, b))
        want = (2 * sp.sqrt(a * b) / (a + b)) ** (ll + sp.Rational(3, 2))
        ok &= sp.simplify(s / want) == 1
    worst = 0.0
    e, c = np.array([3.1, 0.8, 0.3]), np.array([0.2, -0.5, 0.9])
    for ll in range(3):
        parent = libint(ll, e, c)
        for keep in ([True, True, False], [False, False, True]):
            worst = max(worst, abs(piece(ll, e, c, keep)[1] - parent[keep]).max())
    check("split-factor", bool(ok) and worst < 1e-14, f"max deviation {worst:.0e}")


# ----------------------------------------------------------------------------
# The model: contracted s shells in a triclinic cell
# ----------------------------------------------------------------------------

LATTICE = np.array([[4.4, 0.0, 0.0], [0.8, 4.1, 0.0], [-0.5, 0.7, 4.7]])
RECIP = 2 * np.pi * np.linalg.inv(LATTICE).T
VOLUME = abs(np.linalg.det(LATTICE))
ATOMS = np.array([[0.1, -0.2, 0.3], [1.7, 1.9, 1.5]])
OMEGA = 1.0
EPS = 1e-14
GCUT = 2 * OMEGA * np.sqrt(np.log(1 / EPS))
# one general contraction per atom: a long column and its own diffuse primitive
EXPS = [np.array([3.4, 0.9, 0.36]), np.array([1.8, 0.8, 0.42])]
COEFS = [np.array([0.3, 0.6, 0.4]), np.array([0.5, 0.4, 0.5])]
SINGLE = np.array([0.0, 0.0, 1.0])
OBS = [(at, EXPS[at], c) for at in range(2) for c in (COEFS[at], SINGLE)]
AUX = [
    (0, np.array([4.4, 0.7]), np.array([0.7, 0.6])),
    (0, np.array([1.7]), np.array([1.0])),
    (1, np.array([2.1, 0.8]), np.array([-0.4, 0.9])),
    (1, np.array([0.55]), np.array([1.0])),
]
NOBS, NAUX = len(OBS), len(AUX)
# (fractional q, fractional k'); q = 0 and two shifted lattices
CASES = [
    (np.zeros(3), np.zeros(3)),
    (np.array([0.0, 0.0, 1 / 3]), np.array([0.0, 0.0, 2 / 3])),
    (np.array([0.5, 0.25, 0.0]), np.array([0.5, 0.0, 0.0])),
]


def box(n):
    return np.array(list(itertools.product(range(-n, n + 1), repeat=3)))


def functions(shells):
    """[(center, exponents, coefficients of unnormalised Gaussians)]."""
    out = []
    for at, e, c in shells:
        keep = np.asarray(c) != 0
        e, c = np.asarray(e)[keep], np.asarray(c)[keep]
        out.append((ATOMS[at], e, c * (2 * e / np.pi) ** 0.75))
    return out


def normalised(shells):
    return [(at, e, libint(0, e, c)) for at, e, c in shells]


def split(shells, threshold):
    """(compact pieces, smooth pieces), one entry per parent."""
    comp, smooth = [], []
    for at, e, c in shells:
        flag = np.asarray(e) <= threshold
        comp.append((at, *piece(0, e, c, ~flag)))
        smooth.append((at, *piece(0, e, c, flag)))
    return comp, smooth


def erfc_pair(g, gw, d):
    small = d < 1e-7
    d = np.where(small, 1.0, d)
    val = (erf(g * d) - erf(gw * d)) / d
    return np.where(small, 2 * (g - gw) / np.sqrt(np.pi), val)


IMAGES = box(5)
TBOX = box(5)
RSR = 12.0


def sr_three(bra, ket, aux):
    """[(q, k')] -> sum_LT e^{ik'L} e^{-iqT} (m_0 l_L | P_T)_erfc."""
    out = np.zeros((len(CASES), len(bra), len(ket), len(aux)), complex)
    lv, tv = IMAGES @ LATTICE, TBOX @ LATTICE
    pl = np.array([np.exp(2j * np.pi * IMAGES @ kp) for _, kp in CASES])
    pt = np.array([np.exp(-2j * np.pi * TBOX @ q) for q, _ in CASES])
    for i, (ca, ea, wa) in enumerate(functions(bra)):
        for j, (cb, eb, wb) in enumerate(functions(ket)):
            for (a, x), (b, y) in itertools.product(zip(ea, wa), zip(eb, wb)):
                p = a + b
                bp = cb + lv
                k = np.exp(-a * b / p * ((ca - bp) ** 2).sum(1))
                on = np.nonzero(k > 1e-17)[0]
                pos = (a * ca + b * bp[on]) / p
                for m, (cc, ec, wc) in enumerate(functions(aux)):
                    d = np.linalg.norm(pos[:, None] - cc - tv[None], axis=-1)
                    il, it = np.nonzero(d < RSR)
                    for e, z in zip(ec, wc):
                        inv = 1 / p + 1 / e
                        val = erfc_pair(inv**-0.5, (inv + OMEGA**-2) ** -0.5, d[il, it])
                        pre = x * y * z * (np.pi**2 / (p * e)) ** 1.5
                        val = pre * k[on][il] * val
                        for c in range(len(CASES)):
                            out[c, i, j, m] += np.sum(val * pl[c, on[il]] * pt[c, it])
    return out


def sr_two(aux1, aux2):
    """[q] -> sum_T e^{iqT} (P_0 | Q_T)_erfc."""
    out = np.zeros((len(CASES), len(aux1), len(aux2)), complex)
    tv = TBOX @ LATTICE
    pt = np.array([np.exp(2j * np.pi * TBOX @ q) for q, _ in CASES])
    for i, (ca, ea, wa) in enumerate(functions(aux1)):
        for j, (cb, eb, wb) in enumerate(functions(aux2)):
            d = np.linalg.norm(ca - cb - tv, axis=1)
            for (a, x), (b, y) in itertools.product(zip(ea, wa), zip(eb, wb)):
                inv = 1 / a + 1 / b
                val = erfc_pair(inv**-0.5, (inv + OMEGA**-2) ** -0.5, d)
                pre = x * y * (np.pi**2 / (a * b)) ** 1.5
                out[:, i, j] += pt @ (pre * val)
    return out


def aux_ft(aux, kv):
    """X_P(K) = int chi_P e^{-iK.r}."""
    k2 = (kv**2).sum(1)
    out = np.zeros((len(aux), len(kv)), complex)
    for i, (c, e, w) in enumerate(functions(aux)):
        shape = np.exp(-np.outer(k2, 1 / (4 * e))) @ (w * (np.pi / e) ** 1.5)
        out[i] = shape * np.exp(-1j * kv @ c)
    return out


def pair_ft(bra, ket, kv, kp):
    """a_ml(K) = sum_L e^{ik'L} int m_0 l_L e^{-iK.r}."""
    lv = IMAGES @ LATTICE
    ph = np.exp(2j * np.pi * IMAGES @ kp)
    k2 = (kv**2).sum(1)
    out = np.zeros((len(bra), len(ket), len(kv)), complex)
    for i, (ca, ea, wa) in enumerate(functions(bra)):
        for j, (cb, eb, wb) in enumerate(functions(ket)):
            for (a, x), (b, y) in itertools.product(zip(ea, wa), zip(eb, wb)):
                p = a + b
                bp = cb + lv
                k = np.exp(-a * b / p * ((ca - bp) ** 2).sum(1))
                on = k > 1e-17
                pos = (a * ca + b * bp[on]) / p
                s = np.exp(-1j * kv @ pos.T) @ (ph[on] * k[on])
                out[i, j] += x * y * (np.pi / p) ** 1.5 * np.exp(-k2 / (4 * p)) * s
    return out


def kvectors(q, cut):
    n = int(np.ceil(cut * np.linalg.norm(LATTICE, axis=1).max() / (2 * np.pi))) + 1
    k = (box(n) + q) @ RECIP
    k2 = (k**2).sum(1)
    return k[(k2 < cut**2) & (k2 > 1e-12)]


def reference(q, kp):
    """The definition: full kernel, no split, a sphere that converges it."""
    kv = kvectors(q, 19.5)
    v = 4 * np.pi / (kv**2).sum(1) / VOLUME
    x = aux_ft(normalised(AUX), kv)
    a = pair_ft(normalised(OBS), normalised(OBS), kv, kp)
    return (v * x.conj()) @ x.T, np.einsum("g,mlg,pg->mlp", v, a, x.conj())


def split_tensors(lam):
    """J2(q) and J3(k', q) exactly as the split build forms them."""
    obs, aux = normalised(OBS), normalised(AUX)
    oc, os = split(OBS, lam * OMEGA**2 / 2)
    ac, as_ = split(AUX, lam * OMEGA**2)
    j3 = sr_three(obs, oc, ac) + sr_three(oc, os, ac)
    j2 = sr_two(ac, ac)
    c0 = np.pi / (OMEGA**2 * VOLUME)
    zero = np.zeros((1, 3))
    out = []
    for c, (q, kp) in enumerate(CASES):
        kv = kvectors(q, GCUT)
        k2 = (kv**2).sum(1)
        full = 4 * np.pi / k2 / VOLUME
        v_lr = full * np.exp(-k2 / (4 * OMEGA**2))
        v_sr = -full * np.expm1(-k2 / (4 * OMEGA**2))
        x, xc, xs = (aux_ft(s, kv) for s in (aux, ac, as_))
        a, ass = pair_ft(obs, obs, kv, kp), pair_ft(os, os, kv, kp)
        two = j2[c] + (v_lr * x.conj()) @ x.T
        two = two + (v_sr * xs.conj()) @ x.T + (v_sr * xc.conj()) @ xs.T
        wx = (v_lr * x + v_sr * xs).conj()
        three = j3[c] + np.einsum("mlg,pg->mlp", a, wx)
        three = three + np.einsum("g,mlg,pg->mlp", v_sr, ass, xc.conj())
        if not q.any():
            qc = aux_ft(ac, zero)[:, 0]
            s = pair_ft(obs, obs, zero, kp) - pair_ft(os, os, zero, kp)
            two = two - c0 * np.outer(qc, qc)
            three = three - c0 * s * qc
        out.append((two, three))
    return out


def deviations(lam, ref):
    got = split_tensors(lam)
    e2 = max(abs(g[0] - r[0]).max() for g, r in zip(got, ref))
    e3 = max(abs(g[1] - r[1]).max() for g, r in zip(got, ref))
    return e2, e3


def claim_tensors():
    ref = [reference(*c) for c in CASES]
    size = min(abs(r[1]).max() for r in ref)
    e2, e3 = deviations(1.0, ref)
    check(
        "split-tensors",
        e2 < 1e-11 and e3 < 1e-11 and size > 0.1,
        f"J2 {e2:.1e}, J3 {e3:.1e} at three (q, k') (tensor size {size:.1f}, "
        f"sphere {GCUT:.1f})",
    )
    b2, b3 = deviations(12.0, ref)
    check("split-lambda", min(b2, b3) > 1e-9, f"lambda = 12: J2 {b2:.1e}, J3 {b3:.1e}")


# ----------------------------------------------------------------------------
# Column rotation
# ----------------------------------------------------------------------------


def rotate(ll, exps, long, single):
    """rotated_row: (rotated raw column, diagonal of T, T_ks)."""
    q = int(np.nonzero(single)[0][0])
    cut = np.array(long)
    cut[q] = 0.0
    s_k = norm2(ll, exps, long)
    diag = np.sqrt(norm2(ll, exps, cut) / s_k)
    off = long[q] / single[q] * np.sqrt(norm2(ll, exps, single) / s_k)
    return cut, diag, off


def rotated_basis():
    """The rotated shells in parent order and T."""
    shells, t = [], np.eye(NOBS)
    for at in range(2):
        cut, diag, off = rotate(0, EXPS[at], COEFS[at], SINGLE)
        shells += [(at, EXPS[at], cut), (at, EXPS[at], SINGLE)]
        t[2 * at, 2 * at], t[2 * at, 2 * at + 1] = diag, off
    return shells, t


def drop(shells):
    """Zero primitives removed, as drop_zeros."""
    return [(at, e[c != 0], c[c != 0]) for at, e, c in shells]


def claim_map():
    worst, whole = 0.0, True
    for at in range(2):
        for ll in range(3):
            cut, diag, off = rotate(ll, EXPS[at], COEFS[at], SINGLE)
            back = diag * libint(ll, EXPS[at], cut) + off * libint(ll, EXPS[at], SINGLE)
            worst = max(worst, abs(back - libint(ll, EXPS[at], COEFS[at])).max())
    for _, e, _ in drop(rotated_basis()[0]):
        flags = e <= OMEGA**2 / 2
        whole &= bool(flags.all() or not flags.any())
    check(
        "rotation-map",
        worst < 1e-14 and whole,
        f"max deviation {worst:.0e} for l = 0, 1, 2",
    )


def kept_sum(shells):
    """The short-range three-index sum of the split build."""
    oc, os = split(shells, OMEGA**2 / 2)
    ac, _ = split(AUX, OMEGA**2)
    return sr_three(normalised(shells), oc, ac) + sr_three(oc, os, ac)


def claim_rotation():
    shells, t = rotated_basis()
    shells = drop(shells)
    rng = np.random.default_rng(5)
    worst, trace = 0.0, 0.0
    aux = normalised(AUX)
    for build in (
        kept_sum,
        lambda sh: sr_three(normalised(sh), normalised(sh), aux),
    ):
        parent, rot = build(OBS), build(shells)
        back = np.einsum("mi,lj,cijp->cmlp", t, t, rot)
        worst = max(worst, abs(back - parent).max())
        w = rng.standard_normal((NOBS, NOBS, NAUX))
        fwd = np.einsum("mi,lj,mlp->ijp", t, t, w)
        diff = np.einsum("mlp,cmlp->c", w, parent) - np.einsum("ijp,cijp->c", fwd, rot)
        trace = max(trace, abs(diff).max())
    check(
        "rotation-tensors",
        worst < 1e-12 and trace < 1e-11 and abs(t - np.eye(NOBS)).max() > 0.1,
        f"back-transform {worst:.0e}, weights {trace:.0e}",
    )


def main():
    claim_algebra()
    claim_factor()
    claim_tensors()
    claim_map()
    claim_rotation()
    if FAILURES:
        print("FAILED: " + ", ".join(FAILURES))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
