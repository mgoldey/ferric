#!/usr/bin/env python3
"""Proof of the strain derivative (and the force) of the RS-GDF two-electron
energy, unsplit and range split, at Gamma and on a k-point mesh.

Book section: book/src/24-periodic/08-stress.md (#stress-rsgdf). Code:
crates/ferric-pbc/src/rsgdf/strain.rs (fit_strain, aux_ft_strain_shells),
rsgdf/split/deriv.rs, rsgdf/split/kstrain.rs, rsgdf/kpoint/kderiv.rs
(kpoint_fit_gradient, kpoint_fit_strain).

Claims (each prints "(claim X)" and exits nonzero on a mismatch):

  strain-shapes     Symbolic. The one-centre transform with a solid harmonic of
        l = 0, 1, 2 has the strain derivative G_a G_b/(2 alpha) X - G_a X^g_b, and
        the slopes of v_LR and v_SR in K^2 are those coded.

  fit-derivative    For complex Hermitian metrics J2(q) with one eigenvalue below
        the cut and arbitrary J3, dE_2e = Re sum tr[Z dJ3] + Re sum tr[Wm dJ2] with
        the coded Z and the complex Loewner form of Wm, two spins, three k.

  fit-strain        The derivative of E_2e along random strains, unsplit
        (lambda = 0) and split (lambda = 1), on a three-point mesh: real-space
        virials, reciprocal kernel, pair and auxiliary shapes, volume terms and the
        K = 0 terms.

  fit-force         The same for a random displacement of the atoms, split.

The derivatives are compared with an eighth-order central difference of E_2e at
fixed density matrices, fixed fractional k and fixed integer image and G sets.

Planted mistakes in the runner (test_derivation_scripts.py): the v_SR slope
dropped, the metric's K = 0 volume term dropped, the kept-dropped Loewner block
dropped, the smooth-pair energy missing from the volume term, the ket virial
without its image vector.
"""

import itertools
import sys

import numpy as np
import sympy as sp
from scipy.special import erf

FAILURES = []
RNG = np.random.default_rng(17)
C8 = {1: 4 / 5, 2: -1 / 5, 3: 4 / 105, 4: -1 / 280}


def check(claim, ok, detail=""):
    tag = "ok" if ok else "FAIL"
    line = f"[{tag}] (claim {claim}){(': ' + detail) if detail else ''}"
    print(line, flush=True)
    if not ok:
        FAILURES.append(claim)


def slope(f, h=0.01):
    return sum(c * (f(n * h) - f(-n * h)) for n, c in C8.items()) / h


def herm(m):
    return np.swapaxes(m.conj(), -1, -2)


# ----------------------------------------------------------------------------
# Symbolic shapes
# ----------------------------------------------------------------------------


def claim_shapes():
    g = sp.symbols("g0:3", real=True)
    al, w = sp.symbols("alpha omega", positive=True)
    ok = True
    solid = [
        sp.Integer(1),
        *g,
        g[0] * g[1],
        g[1] * g[2],
        g[0] ** 2 - g[1] ** 2,
        2 * g[2] ** 2 - g[0] ** 2 - g[1] ** 2,
    ]
    env = sp.exp(-sum(x**2 for x in g) / (4 * al))
    for y in solid:
        x = y * env
        for a, b in itertools.product(range(3), range(3)):
            # r -> (1 + eps) r maps G -> G - eps^T G: dG_b = -G_a for eps_ab
            exact = sp.diff(x, g[b]) * (-g[a])
            coded = g[a] * g[b] / (2 * al) * x - g[a] * sp.diff(y, g[b]) * env
            ok &= sp.expand((exact - coded) / env) == 0
    k2 = sp.Symbol("k2", positive=True)
    vlr = 4 * sp.pi / k2 * sp.exp(-k2 / (4 * w**2))
    vsr = 4 * sp.pi / k2 - vlr
    ok &= sp.simplify(sp.diff(vlr, k2) + vlr * (1 / k2 + 1 / (4 * w**2))) == 0
    ok &= sp.simplify(sp.diff(vsr, k2) + vsr / k2 - vlr / (4 * w**2)) == 0
    check("strain-shapes", bool(ok), "l = 0, 1, 2 and both kernels")


# ----------------------------------------------------------------------------
# The fitted energy and its derivative weights
# ----------------------------------------------------------------------------

NK = 3
ALPHA = 0.4  # fraction of exact exchange
PAIRS = [(iq, ik) for iq in range(NK) for ik in range(NK)]  # (q, k')


def bra_k(iq, ik):
    return (ik - iq) % NK


def loewner(s, keep):
    """The divided differences of f(s) = 1/s above the cut, 0 below."""
    f = np.where(keep, 1 / np.where(keep, s, 1.0), 0.0)
    n = len(s)
    lo = np.zeros((n, n))
    for i, j in itertools.product(range(n), range(n)):
        if keep[i] and keep[j]:
            lo[i, j] = -f[i] * f[j]
        elif keep[i] != keep[j]:
            lo[i, j] = (f[i] - f[j]) / (s[i] - s[j])
    return f, lo


def h_matrix(j3, dens, iq):
    """H(q), and rho at q = 0."""
    naux = j3.shape[-1]
    h = np.zeros((naux, naux), complex)
    for ik in range(NK):
        t = j3[iq, ik]
        for d in dens:
            left = np.einsum("mlp,ln->mnp", t, d[ik])
            right = np.einsum("nm,mlq->nlq", d[bra_k(iq, ik)], t).conj()
            # tr[J_P D(k') J_Q^H D(k)] = sum left_mnP conj(J_mn'Q D)...
            h -= ALPHA / (2 * NK**2) * np.einsum("mnp,mnq->pq", left, right)
    rho = None
    if iq == 0:
        tot = dens[0] + dens[1]
        rho = np.einsum("kmlp,klm->p", j3[0], tot) / NK
        h += 0.5 * np.outer(rho, rho.conj())
    return h, rho


def fit_energy(j2, j3, dens, cut=0.0):
    e = 0.0
    for iq in range(NK):
        s, u = np.linalg.eigh(j2[iq])
        f, _ = loewner(s, s > cut)
        h, _ = h_matrix(j3, dens, iq)
        e += np.trace((u * f) @ u.conj().T @ h).real
    return e


def fit_weights(j2, j3, dens, cut=0.0):
    """Z^{k'}_P (l, m, P) and Wm(q), as kderiv.rs."""
    n, naux = j3.shape[2], j3.shape[4]
    z = np.zeros((NK, NK, n, n, naux), complex)
    wm = np.zeros((NK, naux, naux), complex)
    for iq in range(NK):
        s, u = np.linalg.eigh(j2[iq])
        f, lo = loewner(s, s > cut)
        fm = (u * f) @ u.conj().T
        h, rho = h_matrix(j3, dens, iq)
        wm[iq] = u @ (lo * (u.conj().T @ h @ u)) @ u.conj().T
        for ik in range(NK):
            t = sum(
                np.einsum("ln,mnq,mk->lkq", d[ik], j3[iq, ik].conj(), d[bra_k(iq, ik)])
                for d in dens
            )
            z[iq, ik] = -ALPHA / NK**2 * np.einsum("pq,lkq->lkp", fm.conj(), t)
            if iq == 0:
                tot = dens[0][ik] + dens[1][ik]
                z[iq, ik] += np.einsum("p,lm->lmp", (fm @ rho).conj(), tot) / NK
    return z, wm


def contract(z, wm, dj3, dj2):
    """Re sum tr[Z dJ3] + Re sum tr[Wm dJ2]; trailing axes of dj are kept."""
    three = np.einsum("qklmp,qkmlp...->...", z, dj3)
    return (three + np.einsum("qab,qba...->...", wm, dj2)).real


def cplx(*shape):
    return RNG.standard_normal(shape) + 1j * RNG.standard_normal(shape)


def densities(n):
    return [(m + herm(m)) / 2 for m in (cplx(NK, n, n), cplx(NK, n, n))]


def claim_fit():
    n, naux = 3, 5
    dens = densities(n)
    worst, gain = 0.0, np.inf
    for _ in range(2):
        g0, g1 = cplx(NK, naux, naux), 0.4 * cplx(NK, naux, naux)
        u = np.linalg.qr(g0)[0]
        spec = np.array([0.02, 0.6, 1.1, 1.7, 2.4])  # one below the cut
        base = (u * spec) @ herm(u)
        d2 = (g1 + herm(g1)) / 2
        t0, t1 = cplx(NK, NK, n, n, naux), 0.5 * cplx(NK, NK, n, n, naux)
        for t in (t0, t1):  # q = 0 with real auxiliaries: Hermitian in (m, l)
            t[0] = (t[0] + t[0].conj().transpose(0, 2, 1, 3)) / 2

        def e_of(x, base=base, d2=d2, t0=t0, t1=t1):
            return fit_energy(base + x * d2, t0 + x * t1, dens, 0.2)

        z, wm = fit_weights(base, t0, dens, 0.2)
        exact = slope(e_of, 0.002)
        worst = max(worst, abs(exact - contract(z, wm, t1, d2)) / abs(exact))
        gain = min(gain, abs(contract(0 * z, wm, t1, d2) / exact))
    check(
        "fit-derivative",
        worst < 1e-10 and gain > 1e-3,
        f"relative deviation {worst:.1e} with one eigenvalue dropped",
    )


# ----------------------------------------------------------------------------
# The strained fit tensors: contracted s shells, 1 x 1 x 3 mesh
# ----------------------------------------------------------------------------

LATTICE = np.array([[4.4, 0.0, 0.0], [0.8, 4.1, 0.0], [-0.5, 0.7, 4.7]])
ATOMS = np.array([[0.1, -0.2, 0.3], [1.7, 1.9, 1.5]])
OMEGA = 1.0
# (atom, exponents, coefficients of the unnormalised Gaussians)
OBS = [
    (0, np.array([1.6, 0.4]), np.array([0.5, 0.25])),
    (1, np.array([0.9, 0.35]), np.array([0.3, 0.2])),
]
AUX = [
    (0, np.array([2.0, 0.6]), np.array([0.8, 0.3])),
    (0, np.array([1.3]), np.array([0.9])),
    (1, np.array([0.7]), np.array([0.5])),
    (1, np.array([1.6, 0.8]), np.array([-0.9, 0.4])),
]
QFRAC = np.array([[0.0, 0.0, i / NK] for i in range(NK)])
IMAGES = np.array(list(itertools.product(range(-5, 6), repeat=3)))
GCUT = 2 * OMEGA * np.sqrt(np.log(1e15))
RSR = 12.0


def split(shells, thr):
    """(compact, smooth) pieces; a missing piece has no primitives."""
    return (
        [(a, e[e > thr], c[e > thr]) for a, e, c in shells],
        [(a, e[e <= thr], c[e <= thr]) for a, e, c in shells],
    )


def outer(x, y):
    return x[..., :, None] * y[..., None, :]


def erfc_pair(inv, d):
    """F(d) of two unit charges and F'(d)/d."""
    g, gw = inv**-0.5, (inv + OMEGA**-2) ** -0.5
    rt = np.sqrt(np.pi)
    small = d < 1e-4
    x = np.where(small, 1.0, d)
    f = (erf(g * x) - erf(gw * x)) / x
    f1 = 2 / rt * (g * np.exp(-((g * x) ** 2)) - gw * np.exp(-((gw * x) ** 2)))
    f1 = (f1 - f) / x**2
    f = np.where(small, 2 / rt * (g - gw - (g**3 - gw**3) * d**2 / 3), f)
    return f, np.where(small, -4 / (3 * rt) * (g**3 - gw**3), f1)


def phase3(l, t):
    """e^{ik'L} e^{-iqT} of every (q, k')."""
    return np.array(
        [np.exp(2j * np.pi * (l @ QFRAC[ik] - t @ QFRAC[iq])) for iq, ik in PAIRS]
    )


def empty(*shape):
    """[value, strain (a, b), force (atom, x)]."""
    return [
        np.zeros(shape, complex),
        np.zeros((*shape, 3, 3), complex),
        np.zeros((*shape, 2, 3), complex),
    ]


def sr_three(bra, ket, aux, atoms, lat, deriv):
    out = empty(NK, NK, len(bra), len(ket), len(aux))
    lv = IMAGES @ lat
    for (i, sa), (j, sb) in itertools.product(enumerate(bra), enumerate(ket)):
        for (a, x), (b, y) in itertools.product(zip(*sa[1:]), zip(*sb[1:])):
            p = a + b
            ca, cb = atoms[sa[0]], atoms[sb[0]] + lv
            kab = np.exp(-a * b / p * ((ca - cb) ** 2).sum(1))
            on = np.nonzero(kab > 1e-18)[0]
            pos = (a * ca + b * cb[on]) / p
            for m, sc in enumerate(aux):
                cc = atoms[sc[0]] + lv
                r = pos[:, None] - cc[None]
                d = np.sqrt((r**2).sum(-1))
                il, it = np.nonzero(d < RSR)
                d, r, image = d[il, it], r[il, it], on[il]
                ph = phase3(IMAGES[image], IMAGES[it])
                for e, z in zip(*sc[1:]):
                    f, f1 = erfc_pair(1 / p + 1 / e, d)
                    pre = x * y * z * (np.pi**2 / (p * e)) ** 1.5 * kab[image]
                    out[0][:, :, i, j, m] += (ph @ (pre * f)).reshape(NK, NK)
                    if not deriv:
                        continue
                    ab = ca - cb[image]
                    pull = -2 * a * b / p * (pre * f)[:, None] * ab
                    push = (pre * f1)[:, None] * r
                    ga, gb = pull + a / p * push, -pull + b / p * push
                    ket_vec = cb[image] - cc[it]
                    vir = outer(ga, ca - cc[it]) + outer(gb, ket_vec)
                    out[1][:, :, i, j, m] += np.tensordot(ph, vir, 1).reshape(
                        NK, NK, 3, 3
                    )
                    for at, g in ((sa[0], ga), (sb[0], gb), (sc[0], -ga - gb)):
                        out[2][:, :, i, j, m, at] += (ph @ g).reshape(NK, NK, 3)
    return out


def sr_two(aux, atoms, lat, deriv):
    out = empty(NK, len(aux), len(aux))
    lv = IMAGES @ lat
    ph = np.exp(2j * np.pi * QFRAC @ IMAGES.T)
    for (i, sa), (j, sb) in itertools.product(enumerate(aux), enumerate(aux)):
        r = atoms[sa[0]] - atoms[sb[0]] - lv
        d = np.sqrt((r**2).sum(1))
        for (a, x), (b, y) in itertools.product(zip(*sa[1:]), zip(*sb[1:])):
            f, f1 = erfc_pair(1 / a + 1 / b, d)
            pre = x * y * (np.pi**2 / (a * b)) ** 1.5
            out[0][:, i, j] += ph @ (pre * f)
            if deriv:
                g = (pre * f1)[:, None] * r
                out[1][:, i, j] += np.tensordot(ph, outer(g, r), 1)
                out[2][:, i, j, sa[0]] += ph @ g
                out[2][:, i, j, sb[0]] -= ph @ g
    return out


def aux_ft(aux, atoms, kv):
    """X_P(K): value, strain (shape only) and force."""
    k2 = (kv**2).sum(1)
    val = np.zeros((len(aux), len(kv)), complex)
    vir = np.zeros((len(aux), len(kv), 3, 3), complex)
    frc = np.zeros((len(aux), len(kv), 2, 3), complex)
    for i, (at, e, c) in enumerate(aux):
        phase = np.exp(-1j * kv @ atoms[at])
        for a, x in zip(e, c):
            v = x * (np.pi / a) ** 1.5 * np.exp(-k2 / (4 * a)) * phase
            val[i] += v
            vir[i] += (v / (2 * a))[:, None, None] * outer(kv, kv)
            frc[i, :, at] += -1j * v[:, None] * kv
    return val, vir, frc


def pair_ft(shells, thr, atoms, lat, kv, deriv):
    """a_ml(K) = sum_L e^{ik'L} int m_0 l_L e^{-iK.r}, k' on the first axis: the
    full pairs and the pairs of two smooth primitives (exponent <= thr)."""
    n, nk = len(shells), len(kv)
    k2 = (kv**2).sum(1)
    lv = IMAGES @ lat
    ph = np.exp(2j * np.pi * IMAGES @ QFRAC.T)
    out = []
    for _ in range(2):
        out.append(
            [
                np.zeros((NK, n, n, nk), complex),
                np.zeros((NK, n, n, nk, 3, 3), complex),
                np.zeros((NK, n, n, nk, 2, 3), complex),
            ]
        )
    for (i, sa), (j, sb) in itertools.product(enumerate(shells), enumerate(shells)):
        for (a, x), (b, y) in itertools.product(zip(*sa[1:]), zip(*sb[1:])):
            p = a + b
            ca, cb = atoms[sa[0]], atoms[sb[0]] + lv
            ab = ca - cb
            kab = np.exp(-a * b / p * (ab**2).sum(1))
            on = kab > 1e-17
            ab = ab[on]
            pos = (a * ca + b * cb[on]) / p
            shape = x * y * (np.pi / p) ** 1.5 * np.exp(-k2 / (4 * p))
            waves = shape[:, None] * np.exp(-1j * kv @ pos.T)
            targets = out if a <= thr and b <= thr else out[:1]
            for ik in range(NK):
                c = (ph[:, ik] * kab)[on]
                v = waves @ c
                for o in targets:
                    o[0][ik, i, j] += v
                if not deriv:
                    continue
                cab = c[:, None] * ab
                vir = -2 * a * b / p * waves @ outer(cab, ab).reshape(-1, 9)
                vir = vir.reshape(-1, 3, 3) + (v / (2 * p))[:, None, None] * outer(
                    kv, kv
                )
                pull = -2 * a * b / p * (waves @ cab)
                shift = -1j * v[:, None] * kv
                for o in targets:
                    o[1][ik, i, j] += vir
                    o[2][ik, i, j, :, sa[0]] += pull + a / p * shift
                    o[2][ik, i, j, :, sb[0]] += -pull + b / p * shift
    return out


def g_integers(q):
    rec = 2 * np.pi * np.linalg.inv(LATTICE).T
    g = np.array(list(itertools.product(range(-11, 12), repeat=3)))
    k2 = (((g + q) @ rec) ** 2).sum(1)
    return g[(k2 < GCUT**2) & (k2 > 1e-12)]


GSETS = [g_integers(q) for q in QFRAC]


def product_rule(w, dw, a, b, form, deriv):
    """sum_K w a conj(b): value, strain and force. `form` is an einsum of
    (w, a, conj b) with K contracted; dw is the strain of w."""
    lhs, res = form.split("->")
    iw, ia, ib = lhs.split(",")
    val = np.einsum(form, w, a[0], b[0].conj(), optimize=True)
    if not deriv:
        return [val, 0.0, 0.0]
    vir = np.einsum(f"{iw}xy,{ia},{ib}->{res}xy", dw, a[0], b[0].conj(), optimize=True)
    out = [val, vir, 0.0]
    for n in (1, 2):
        da = f"{iw},{ia}xy,{ib}->{res}xy"
        db = f"{iw},{ia},{ib}xy->{res}xy"
        out[n] = (
            out[n]
            + np.einsum(da, w, a[n], b[0].conj(), optimize=True)
            + np.einsum(db, w, a[0], b[n].conj(), optimize=True)
        )
    return out


def tensors(lam, atoms, lat, deriv=False):
    """J2(q), J3(q, k') of the coded build; with deriv also strain and force."""
    thr = lam * OMEGA**2 / 2
    oc, os = split(OBS, thr)
    ac, as_ = split(AUX, lam * OMEGA**2)
    vol = abs(np.linalg.det(lat))
    rec = 2 * np.pi * np.linalg.inv(lat).T
    c0 = np.pi / (OMEGA**2 * vol)
    # (1) the kept real-space sums
    j3 = sr_three(OBS, oc, ac, atoms, lat, deriv)
    more = sr_three(oc, os, ac, atoms, lat, deriv)
    j3 = [x + y for x, y in zip(j3, more)]
    j2 = sr_two(ac, atoms, lat, deriv)
    eye = np.eye(3)

    def add(target, idx, parts, sign=1.0, volume=1.0):
        """A term with 1/Omega: value, its strain - delta E, its force."""
        target[0][idx] += sign * parts[0]
        if deriv:
            target[1][idx] += sign * (
                parts[1] - volume * parts[0][..., None, None] * eye
            )
            target[2][idx] += sign * parts[2]

    for iq, q in enumerate(QFRAC):
        kv = (GSETS[iq] + q) @ rec
        k2 = (kv**2).sum(1)
        full = 4 * np.pi / k2 / vol
        w_lr = full * np.exp(-k2 / (4 * OMEGA**2))
        w_sr = -full * np.expm1(-k2 / (4 * OMEGA**2))
        kk = -2 * outer(kv, kv)
        d_lr = -w_lr * (1 / k2 + 1 / (4 * OMEGA**2))
        d_sr = -w_sr / k2 + w_lr / (4 * OMEGA**2)
        lr = (w_lr, d_lr[:, None, None] * kk)
        sr = (w_sr, d_sr[:, None, None] * kk)
        x, xc, xs = (aux_ft(s, atoms, kv) for s in (AUX, ac, as_))
        # (2) metric: v_LR X*X + v_SR (Xs* X + Xc* Xs)
        for w, left, right in ((lr, x, x), (sr, xs, x), (sr, xc, xs)):
            add(j2, iq, product_rule(*w, right, left, "g,qg,pg->pq", deriv))
        # (3) three-index: conj(v_LR X + v_SR Xs) a + v_SR conj(Xc) a_ss
        every, every_ss = pair_ft(OBS, thr, atoms, lat, kv, deriv)
        for ik in range(NK):
            a, ass = [t[ik] for t in every], [t[ik] for t in every_ss]
            for w, pair, right in ((lr, a, x), (sr, a, xs)):
                add(j3, (iq, ik), product_rule(*w, pair, right, "g,mlg,pg->mlp", deriv))
            smooth = product_rule(*sr, ass, xc, "g,mlg,pg->mlp", deriv)
            smooth_volume = 1.0
            add(j3, (iq, ik), smooth, volume=smooth_volume)
    # (4) K = 0: only q = 0, with the kept charges
    zero = np.zeros((1, 3))
    qc = aux_ft(ac, atoms, zero)[0][:, 0]
    metric_volume = 1.0
    qq = np.outer(qc, qc)
    add(j2, 0, [c0 * qq, 0 * eye, 0.0], -1.0, metric_volume)
    every, every_ss = pair_ft(OBS, thr, atoms, lat, zero, deriv)
    for ik in range(NK):
        parts = [
            c0 * np.einsum("ml...,p->mlp...", (u - v)[ik][:, :, 0], qc)
            for u, v in zip(every, every_ss)
        ]
        add(j3, (0, ik), parts, -1.0)
    return j2, j3


def claim_strain():
    dens = densities(len(OBS))
    worst = {"strain": 0.0, "force": 0.0}
    size = {"strain": np.inf, "force": np.inf}
    energies = []
    for lam in (0.0, 1.0):
        j2, j3 = tensors(lam, ATOMS, LATTICE, True)
        z, wm = fit_weights(j2[0], j3[0], dens)
        energies.append(fit_energy(j2[0], j3[0], dens))

        def e_of(atoms, lat, lam=lam):
            a, b = tensors(lam, atoms, lat)
            return fit_energy(a[0], b[0], dens)

        coded = {
            "strain": contract(z, wm, j3[1], j2[1]),
            "force": contract(z, wm, j3[2], j2[2]),
        }
        eps, u = RNG.uniform(-1, 1, (3, 3)), RNG.uniform(-1, 1, (2, 3))
        # signs of the coded force: its components then add up instead of cancelling
        u = abs(u) * np.sign(coded["force"])

        def strained(t, eps=eps, e_of=e_of):
            m = np.eye(3) + t * eps
            return e_of(ATOMS @ m.T, LATTICE @ m.T)

        def moved(t, u=u, e_of=e_of):
            return e_of(ATOMS + t * u, LATTICE)

        cases = [("strain", eps, strained)]
        if lam:
            cases.append(("force", u, moved))
        for key, direction, path in cases:
            exact = slope(path)
            got = (coded[key] * direction).sum()
            worst[key] = max(worst[key], abs(got - exact))
            size[key] = min(size[key], abs(exact))
    same = abs(energies[0] - energies[1])
    for key, claim in (("strain", "fit-strain"), ("force", "fit-force")):
        check(
            claim,
            worst[key] < 1e-10 and size[key] > 1e-3 and same < 1e-11,
            f"max |coded - difference| = {worst[key]:.1e} (smallest derivative "
            f"{size[key]:.1e}); split - unsplit energy {same:.0e}",
        )


def main():
    claim_shapes()
    claim_fit()
    claim_strain()
    if FAILURES:
        print("FAILED: " + ", ".join(FAILURES))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
