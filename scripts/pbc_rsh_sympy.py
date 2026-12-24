#!/usr/bin/env python3
"""Proof of ferric-pbc's range-separated exact exchange: the attenuated
kernel, its K = 0 treatment, and its force and strain derivatives.

Book sections: book/src/24-periodic/04-exchange-divergence.md
(#exchange-divergence-rsh, #exchange-divergence-rsh-derivatives). Code:
crates/ferric-pbc/src/rsh.rs (RshParams, madelung_lr, madelung_lr_strain),
kdense_aft.rs (the k-point exchange kernel), rsgdf/kpoint/klr.rs (the
attenuated fit), kgrad.rs (rsh_kernel), kstress.rs (StrainKernel,
dense_two_electron_strain), gamma_rsh.rs (the 1x1x1 route).

Conventions, per cell and per spin (D_s(k) is a spin density):

    v(r) = c_sr erfc(w r)/r + c_lr erf(w r)/r
    v(K) = 4 pi f(K^2)/K^2,   f = c_sr + (c_lr - c_sr) exp(-K^2/4 w^2)
    P^{k'}_mn(K) = sum_L e^{ik'.L} int phi_m(r) phi_n(r - L) e^{-iK.r}
    E_x = - (1/(2 Omega Nk^2)) sum_s sum_{k,k'} sum_{K in G + k' - k, K != 0}
              v(K) tr[P^{k'}(K) D_s(k') P^{k'}(K)^H D_s(k)]
          - (v_mix/(2 Nk)) sum_s sum_k tr[D_s S D_s S]
    v_mix = c_sr v_M + (c_lr - c_sr) v_LR(w)     of the diag(N) supercell

Claims (each prints "(claim X)" and exits nonzero on a mismatch):

  rsh-kernel        Symbolic. erf(w r)/r is an integral over Gaussians, whose
        transform integrates to (4 pi/K^2) exp(-K^2/4 w^2); hence v(K). The
        erfc part tends to pi/w^2 at K = 0, the erf part diverges. dv/dK^2 is
        the coded kernel_slope.

  rsh-probe         v_M - v_LR(w) = pi/(w^2 Omega) - sum_{L!=0} erfc(w L)/L on
        a triclinic lattice: the short-range constant is the finite K = 0 term
        of the erfc kernel minus the hole's erfc interaction with its images.

  rsh-supercell     E_x on a 1x1x3 mesh of a triclinic two-atom s+p cell is one
        third of the Gamma exchange energy of the 1x1x3 supercell, for two spin
        densities and three (c_sr, c_lr). With c_sr = c_lr = c it is c times
        the bare exchange. K = c_sr K_bare + (c_lr - c_sr) K_erf.

  rsh-madelung-strain   The coded strain derivatives of v_M and v_LR(w), mixed,
        equal the exact derivative of v_mix.

  rsh-force         The derivative of E_x with respect to the atoms at fixed
        D_s(k): the bare-kernel force with v -> v f, and the overlap term with
        v_mix.

  rsh-strain        The derivative of E_x with respect to a homogeneous strain
        at fixed Miller indices, fractional k and D_s(k): kernel slope, pair
        transforms, volume, overlap and v_mix.

"Exact derivative" is a complex step: complex Bloch quantities are carried as
real 2x2 blocks, so the step's imaginary unit never meets the Bloch phase's.

Planted mistakes in the runner (test_derivation_scripts.py): the background
pi/(w^2 Omega) dropped, the primitive cell's Madelung constant on the mesh, the
volume term of the Madelung strain dropped, the erf and erfc fractions
exchanged in the analytic force, f' dropped from the kernel slope.
"""

import itertools
import math
import sys

import numpy as np
import sympy as sp

FAILURES = []


def check(claim, ok, detail=""):
    tag = "ok" if ok else "FAIL"
    print(f"[{tag}] (claim {claim}){(': ' + detail) if detail else ''}", flush=True)
    if not ok:
        FAILURES.append(claim)


# ----------------------------------------------------------------------------
# rsh-kernel: symbolic
# ----------------------------------------------------------------------------


def claim_kernel():
    r, t, w, kk, x = sp.symbols("r t omega K x", positive=True)
    csr, clr = sp.symbols("c_sr c_lr", real=True)
    # erf(w r)/r = (2/sqrt(pi)) int_0^w exp(-r^2 t^2) dt
    lhs = 2 / sp.sqrt(sp.pi) * sp.integrate(sp.exp(-(r**2) * t**2), (t, 0, w))
    ok = sp.simplify(lhs - sp.erf(w * r) / r) == 0
    # the transform of one Gaussian, by the radial integral
    gauss = sp.integrate(
        4 * sp.pi * r / kk * sp.sin(kk * r) * sp.exp(-(r**2) * t**2), (r, 0, sp.oo)
    )
    known = (sp.pi / t**2) ** sp.Rational(3, 2) * sp.exp(-(kk**2) / (4 * t**2))
    ok &= sp.simplify(gauss - known) == 0
    # its t integral: v_w has the right t-derivative and vanishes at w -> 0
    v_erf = 4 * sp.pi / kk**2 * sp.exp(-(kk**2) / (4 * w**2))
    integrand = 2 / sp.sqrt(sp.pi) * known.subs(t, w)
    ok &= sp.simplify(sp.diff(v_erf, w) - integrand) == 0
    ok &= sp.limit(v_erf, w, 0, "+") == 0
    # w -> infinity is the bare Coulomb kernel, so erfc is the difference
    ok &= sp.limit(v_erf, w, sp.oo) == 4 * sp.pi / kk**2
    v_erfc = 4 * sp.pi / kk**2 - v_erf
    mixed = csr * v_erfc + clr * v_erf
    f = csr + (clr - csr) * sp.exp(-(kk**2) / (4 * w**2))
    ok &= sp.simplify(mixed - 4 * sp.pi / kk**2 * f) == 0
    ok &= sp.limit(v_erfc, kk, 0, "+") == sp.pi / w**2
    ok &= sp.limit(v_erf, kk, 0, "+") == sp.oo
    # kernel_slope, with x = K^2
    fx = csr + (clr - csr) * sp.exp(-x / (4 * w**2))
    v = 4 * sp.pi / x * fx
    fslope = -(clr - csr) * sp.exp(-x / (4 * w**2)) / (4 * w**2)
    ok &= sp.simplify(sp.diff(v, x) - (-v / x + 4 * sp.pi / x * fslope)) == 0
    check("rsh-kernel", bool(ok), "transform, K = 0 limits and slope of 4 pi f/K^2")


# ----------------------------------------------------------------------------
# Lattice and Madelung constants (analytic functions of the lattice)
# ----------------------------------------------------------------------------

LAT = np.array([[4.1, 0.0, 0.0], [0.7, 4.4, 0.0], [-0.5, 0.6, 3.9]])
MESH = (1, 1, 3)
NK = 3
STEP = 1e-30


def vol(lat):
    return np.dot(lat[0], np.cross(lat[1], lat[2]))


def recip(lat):
    b = [np.cross(lat[(i + 1) % 3], lat[(i + 2) % 3]) for i in range(3)]
    return 2 * math.pi * np.array(b) / vol(lat)


def box(n):
    return np.array(list(itertools.product(range(-n, n + 1), repeat=3)))


def norms2(v):
    return (v * v).sum(axis=-1)


def erfc(z):
    """erfc for a possibly complex-stepped argument."""
    re = np.vectorize(math.erfc)(np.real(z))
    if np.iscomplexobj(z):
        slope = -2 / math.sqrt(math.pi) * np.exp(-(np.real(z) ** 2))
        return re + 1j * np.imag(z) * slope
    return re


def in_sphere(rows, radius):
    """Integer vectors n != 0 with |n @ rows| < radius."""
    # |n_i| <= radius |b_i|, with b the dual rows (rows @ b^T = 1)
    dual = np.linalg.inv(rows).T
    top = [int(radius * math.sqrt(x @ x)) + 1 for x in dual]
    ints = np.array(list(itertools.product(*(range(-t, t + 1) for t in top))))
    n2 = norms2(ints @ rows)
    return ints[(n2 < radius**2) & (n2 > 1e-12)]


def lattice_lists(lat, eta):
    """The translations and Miller indices a sum split at eta needs."""
    return (
        in_sphere(np.real(lat), 6.5 / eta),
        in_sphere(np.real(recip(lat)), 13 * eta),
    )


def madelung_full(lat, eta=0.75):
    """v_M: minus twice the Ewald energy of a unit charge with its background."""
    tl, gl = lattice_lists(lat, eta)
    r = np.sqrt(norms2(tl @ lat))
    g2 = norms2(gl @ recip(lat))
    real = (erfc(eta * r) / r).sum()
    rec = 4 * math.pi / vol(lat) * (np.exp(-g2 / (4 * eta**2)) / g2).sum()
    return 2 * eta / math.sqrt(math.pi) + math.pi / (eta**2 * vol(lat)) - real - rec


def madelung_lr(lat, w):
    _, gl = lattice_lists(lat, w)
    g2 = norms2(gl @ recip(lat))
    s = (np.exp(-g2 / (4 * w**2)) / g2).sum()
    return 2 * w / math.sqrt(math.pi) - 4 * math.pi / vol(lat) * s


def madelung_lr_strain(lat, w):
    """rsh.rs::madelung_lr_strain."""
    _, gl = lattice_lists(lat, w)
    g = gl @ recip(lat)
    g2 = norms2(g)
    e = np.exp(-g2 / (4 * w**2)) / g2
    de = -e * (1 / g2 + 1 / (4 * w**2))
    out = np.eye(3) * e.sum() + 2 * np.einsum("g,ga,gb->ab", de, g, g)
    return 4 * math.pi / vol(lat) * out


def madelung_full_strain(lat, eta=0.75):
    """ewald.rs::madelung_strain: background, real-space and G-space parts."""
    tl, _ = lattice_lists(lat, eta)
    x = tl @ lat
    r = np.sqrt(norms2(x))
    dr = (
        -erfc(eta * r) / r**2
        - 2 * eta / math.sqrt(math.pi) * np.exp(-((eta * r) ** 2)) / r
    )
    out = -np.eye(3) * math.pi / (eta**2 * vol(lat))
    out = out - np.einsum("l,la,lb->ab", dr / r, x, x)
    return out + madelung_lr_strain(lat, eta)


def mix(rsh, full, lr):
    _, csr, clr = rsh
    return csr * full + (clr - csr) * lr


def v_mix(lat, rsh):
    return mix(rsh, madelung_full(lat), madelung_lr(lat, rsh[0]))


def supercell(lat):
    return np.array([n * a for n, a in zip(MESH, lat)])


def claim_probe():
    worst = 0.0
    for lat in (LAT, supercell(LAT)):
        v_m = madelung_full(lat)
        worst = max(worst, abs(v_m - madelung_full(lat, 0.6)))
        for w in (0.55, 0.8, 1.3):
            tl, _ = lattice_lists(lat, w)
            r = np.sqrt(norms2(tl @ lat))
            sr = math.pi / (w**2 * vol(lat)) - (erfc(w * r) / r).sum()
            worst = max(worst, abs(v_m - madelung_lr(lat, w) - sr))
    check(
        "rsh-probe",
        worst < 1e-12,
        f"max |v_M - v_LR - (pi/(w^2 Omega) - erfc images)| = {worst:.1e}",
    )


def strained(lat, a, b, h):
    eps = np.eye(3, dtype=complex)
    eps[a, b] += 1j * h
    return lat @ eps.T


def claim_madelung_strain():
    worst = 0.0
    size = 0.0
    for rsh in ((0.6, 0.25, 0.0), (0.9, 0.19, 0.65), (0.7, 0.0, 1.0)):
        code = mix(
            rsh,
            madelung_full_strain(LAT),
            madelung_lr_strain(LAT, rsh[0]),
        )
        for a in range(3):
            for b in range(3):
                exact = v_mix(strained(LAT, a, b, STEP), rsh).imag / STEP
                worst = max(worst, abs(exact - code[a, b]))
                size = max(size, abs(exact))
    check(
        "rsh-madelung-strain",
        worst < 1e-12 and size > 0.05,
        f"max |coded - exact| = {worst:.1e} (largest {size:.2f})",
    )


# ----------------------------------------------------------------------------
# Pair transforms
# ----------------------------------------------------------------------------

POS = np.array([[0.2, -0.3, 0.1], [1.9, 1.4, 1.6]])
# (atom, exponent, angular exponents)
BASIS = [
    (0, 0.62, (0, 0, 0)),
    (0, 0.55, (0, 0, 1)),
    (1, 0.70, (0, 0, 0)),
    (1, 0.48, (1, 0, 0)),
]
IMAGES = box(3)
# The 3x supercell along the third axis needs fewer images there.
IMAGES_SC = IMAGES[abs(IMAGES[:, 2]) <= 1]
KCUT = 4.2


class Cx:
    """A complex number whose parts may themselves carry the complex step."""

    def __init__(self, re, im):
        self.re, self.im = re, im

    def __mul__(self, o):
        if isinstance(o, Cx):
            return Cx(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
        return Cx(self.re * o, self.im * o)

    __rmul__ = __mul__

    def __add__(self, o):
        return Cx(self.re + o.re, self.im + o.im)


def ft1(i, j, a, b, xa, xb, k):
    """int (x-A)^i (x-B)^j exp(-a(x-A)^2 - b(x-B)^2) exp(-ikx) dx."""
    p = a + b
    xp = (a * xa + b * xb) / p
    if i == 0 and j == 0:
        amp = (
            np.sqrt(math.pi / p)
            * np.exp(-a * b / p * (xa - xb) ** 2)
            * np.exp(-(k**2) / (4 * p))
        )
        return Cx(amp * np.cos(k * xp), -amp * np.sin(k * xp))
    if i > 0:
        out = Cx(xp - xa, -k / (2 * p)) * ft1(i - 1, j, a, b, xa, xb, k)
        if i > 1:
            out = out + ft1(i - 2, j, a, b, xa, xb, k) * ((i - 1) / (2 * p))
        if j > 0:
            out = out + ft1(i - 1, j - 1, a, b, xa, xb, k) * (j / (2 * p))
        return out
    out = Cx(xp - xb, -k / (2 * p)) * ft1(0, j - 1, a, b, xa, xb, k)
    if j > 1:
        out = out + ft1(0, j - 2, a, b, xa, xb, k) * ((j - 1) / (2 * p))
    return out


def prim(pa, li, pb, lj, a, b, kv):
    """The 3-d transform for one bra centre and many ket images; kv is (nK,3)."""
    out = None
    for x in range(3):
        f = ft1(li[x], lj[x], a, b, pa[x], pb[:, x][:, None], kv[:, x][None, :])
        out = f if out is None else out * f
    return out


def bump(li, x, d):
    li = list(li)
    li[x] += d
    return tuple(li)


def pair(basis, pos, lat, kbloch, kv, images=IMAGES, deriv=False):
    """P^{k'}(K) as Cx arrays (n, n, nK). kbloch is fractional (k'.L is exact).

    deriv: also, as plain complex sums over the images B = B_0 + L,
      dbra[x]     sum_L phase dP_L/dA_x,
      lever[x][y] sum_L phase dP_L/dA_x (A - B)_y,
      moment[x]   sum_L phase <(r - B)_x>.
    """
    n = len(basis)
    trans = images @ lat
    phase = 2 * math.pi * (images @ kbloch)
    ph = Cx(np.cos(phase)[:, None], np.sin(phase)[:, None])
    dtype = complex if np.iscomplexobj(pos) or np.iscomplexobj(lat) else float
    pre = np.zeros((n, n, len(kv)), dtype)
    pim = np.zeros((n, n, len(kv)), dtype)
    out = {
        "dbra": np.zeros((3, n, n, len(kv)), complex),
        "lever": np.zeros((3, 3, n, n, len(kv)), complex),
        "moment": np.zeros((3, n, n, len(kv)), complex),
    }
    for m, (am, a, lm) in enumerate(basis):
        for q, (aq, b, lq) in enumerate(basis):
            pa, pb = pos[am], pos[aq] + trans
            val = prim(pa, lm, pb, lq, a, b, kv)
            tot = ph * val
            pre[m, q] = tot.re.sum(axis=0)
            pim[m, q] = tot.im.sum(axis=0)
            if not deriv:
                continue
            phc = np.exp(1j * phase)[:, None]
            for x in range(3):
                up = prim(pa, bump(lm, x, 1), pb, lq, a, b, kv)
                up = up.re + 1j * up.im
                d = 2 * a * up
                if lm[x] > 0:
                    lo = prim(pa, bump(lm, x, -1), pb, lq, a, b, kv)
                    d = d - lm[x] * (lo.re + 1j * lo.im)
                out["dbra"][x, m, q] = (phc * d).sum(axis=0)
                for y in range(3):
                    lev = (pa[y] - pb[:, y])[:, None]
                    out["lever"][x, y, m, q] = (phc * d * lev).sum(axis=0)
                t = prim(pa, lm, pb, bump(lq, x, 1), a, b, kv)
                out["moment"][x, m, q] = (phc * (t.re + 1j * t.im)).sum(axis=0)
    p = Cx(pre, pim)
    return (p, out) if deriv else p


def rep(m):
    """Real 2n x 2n representation of a complex matrix stack (n, n, nK)."""
    if isinstance(m, Cx):
        re, im = m.re, m.im
    else:
        re, im = m.real, m.imag
    top = np.concatenate([re, -im], axis=1)
    return np.concatenate([top, np.concatenate([im, re], axis=1)], axis=0)


KFRAC = np.array([[0.0, 0.0, i / 3] for i in range(NK)])


def miller(lat, qfrac, kcut=KCUT):
    ints = box(9)
    kv = (ints + qfrac) @ recip(np.real(lat))
    n2 = norms2(kv)
    return (ints + qfrac)[(n2 < kcut**2) & (n2 > 1e-12)]


def factor(rsh, k2):
    w, csr, clr = rsh
    return csr + (clr - csr) * np.exp(-k2 / (4 * w**2))


def exchange(basis, pos, lat, kfrac, dms, cases, ref=LAT, images=IMAGES):
    """E_x per cell, in real arithmetic, for each (rsh, v_mix) of `cases`.

    dms[s][k] is complex Hermitian. The Miller list is the sphere of the
    unstrained lattice `ref`.
    """
    nk = len(kfrac)
    es = [0.0] * len(cases)
    ds = [[rep(d) for d in dm] for dm in dms]
    for i in range(nk):
        for j in range(nk):
            kv = miller(ref, kfrac[j] - kfrac[i]) @ recip(lat)
            k2 = norms2(kv)
            p = rep(pair(basis, pos, lat, kfrac[j], kv, images)).transpose(2, 0, 1)
            tr = 0.0
            for d in ds:
                pdp = p @ d[j] @ p.transpose(0, 2, 1)
                tr = tr + 0.5 * (pdp * d[i].T).sum(axis=(1, 2))
            for c, (rsh, _) in enumerate(cases):
                v = 4 * math.pi / k2 * factor(rsh, k2)
                es[c] = es[c] - (v * tr).sum() / (2 * vol(lat) * nk**2)
    for k in range(nk):
        sr = pair(basis, pos, lat, kfrac[k], np.zeros((1, 3)), images)
        s = rep(Cx(sr.re[:, :, 0], sr.im[:, :, 0]))
        for d in ds:
            t = d[k] @ s
            for c, (_, v_mad) in enumerate(cases):
                es[c] = es[c] - v_mad / (2 * nk) * 0.5 * np.sum(t * t.T)
    return np.array(es)


# ----------------------------------------------------------------------------
# Densities
# ----------------------------------------------------------------------------


def densities(seed=5):
    """Two spin densities as real hopping blocks D_T, T = 0, 1, 2 (cyclic)."""
    rng = np.random.default_rng(seed)
    n = len(BASIS)
    out = []
    for scale in (0.5, 0.3):
        d1 = scale * rng.normal(size=(n, n))
        d0 = scale * rng.normal(size=(n, n))
        out.append([d0 + d0.T, d1, d1.T])
    return out


def to_k(blocks):
    """D(k) = sum_T e^{ik.T} D_{0,T}, with D_{0,T} real."""
    return [
        sum(np.exp(2j * math.pi * k[2] * t) * b for t, b in enumerate(blocks))
        for k in KFRAC
    ]


def to_super(blocks):
    n = len(BASIS)
    d = np.zeros((3 * n, 3 * n))
    for i in range(3):
        for j in range(3):
            d[i * n : (i + 1) * n, j * n : (j + 1) * n] = blocks[(j - i) % 3]
    return d


RSH_CASES = [(0.45, 0.25, 0.0), (0.6, 0.19, 0.65), (0.5, 0.0, 1.0)]


def claim_supercell():
    blocks = densities()
    dk = [to_k(b) for b in blocks]
    dsc = [[to_super(b).astype(complex)] for b in blocks]
    sc = supercell(LAT)
    basis_sc = [(a + 2 * c, ex, lm) for c in range(3) for (a, ex, lm) in BASIS]
    pos_sc = np.concatenate([POS + c * LAT[2] for c in range(3)])
    mad_lat = supercell(LAT)
    bare, same = (1.0, 1.0, 1.0), (0.7, 0.3, 0.3)
    cases = [*RSH_CASES, bare, same]
    e_k = exchange(
        BASIS, POS, LAT, KFRAC, dk, [(rsh, v_mix(mad_lat, rsh)) for rsh in cases]
    )
    e_sc = exchange(
        basis_sc,
        pos_sc,
        sc,
        np.zeros((1, 3)),
        dsc,
        [(rsh, v_mix(sc, rsh)) for rsh in cases],
        sc,
        IMAGES_SC,
    )
    worst = abs(e_k - e_sc / 3).max()
    size = abs(e_k).max()
    limit = abs(e_k[4] - 0.3 * e_k[3])
    check(
        "rsh-supercell",
        worst < 1e-11 and limit < 1e-12 and size > 0.1,
        f"max |E(mesh) - E(supercell)/3| = {worst:.1e} (largest {size:.2f}); "
        f"c_sr = c_lr limit {limit:.1e}",
    )


# ----------------------------------------------------------------------------
# Force and strain
# ----------------------------------------------------------------------------


def atom_mask(atom):
    return np.array([b[0] == atom for b in BASIS], float)


def analytic(dms, rsh, want):
    """The coded force dE/dR (want='force') or dE/d eps (want='strain')."""
    lat, nk, om = LAT, NK, vol(LAT)
    n = len(BASIS)
    grad = np.zeros((2, 3))
    sig = np.zeros((3, 3))
    w, csr, clr = rsh
    e_two = 0.0
    c = -1 / (2 * om * nk**2)
    for i in range(nk):
        for j in range(nk):
            kv = miller(lat, KFRAC[j] - KFRAC[i]) @ recip(lat)
            k2 = norms2(kv)
            f = csr + (clr - csr) * np.exp(-k2 / (4 * w**2))
            v = 4 * math.pi / k2 * f
            fslope = -(clr - csr) * np.exp(-k2 / (4 * w**2)) / (4 * w**2)
            slope = -v / k2 + 4 * math.pi / k2 * fslope
            pr, dp = pair(BASIS, POS, lat, KFRAC[j], kv, deriv=True)
            p = pr.re + 1j * pr.im
            y = np.zeros((n, n, len(kv)), complex)
            for d in dms:
                y += np.einsum("ab,cbg,cd->adg", d[j], p.conj(), d[i])
            phi = np.einsum("mng,nmg->g", p, y).real
            e_two += c * (v * phi).sum()
            if want == "force":
                for x in range(3):
                    bra = dp["dbra"][x]
                    ket = -1j * kv[:, x] * p - bra
                    for at in range(2):
                        q = bra * atom_mask(at)[:, None, None]
                        q = q + ket * atom_mask(at)[None, :, None]
                        dphi = 2 * np.einsum("mng,nmg->g", q, y).real
                        grad[at, x] += c * (v * dphi).sum()
                continue
            for a in range(3):
                for b in range(3):
                    dphi = 2 * np.einsum("mng,nmg->g", strain_dp(dp, kv, a, b), y)
                    kshape = slope * -2 * kv[:, a] * kv[:, b]
                    sig[a, b] += c * (kshape * phi + v * dphi.real).sum()
    if want == "strain":
        sig -= np.eye(3) * e_two  # the volume term
    vm = v_mix(supercell(lat), rsh)
    trace = 0.0
    for k in range(nk):
        kz = np.zeros((1, 3))
        pr, dp = pair(BASIS, POS, lat, KFRAC[k], kz, deriv=True)
        s = (pr.re + 1j * pr.im)[:, :, 0]
        m = -vm / nk * sum(d[k] @ s @ d[k] for d in dms)
        trace += sum(np.trace(d[k] @ s @ d[k] @ s).real for d in dms) / nk
        for x in range(3):
            bra = dp["dbra"][x][:, :, 0]
            for at in range(2):
                ds = bra * atom_mask(at)[:, None] - bra * atom_mask(at)[None, :]
                grad[at, x] += np.trace(ds @ m).real if want == "force" else 0
            for b in range(3):
                sig[x, b] += np.trace(dp["lever"][x, b][:, :, 0] @ m).real
    if want == "force":
        return grad
    dvm = mix(
        rsh,
        madelung_full_strain(supercell(lat)),
        madelung_lr_strain(supercell(lat), w),
    )
    return sig - 0.5 * dvm * trace


def strain_dp(dp, kv, a, b):
    """dP/d eps_ab at fixed Miller index and fractional k.

    The bra centre A and the ket image B move by eps A and eps B, and
    dP_L/dB_a = -iK_a P_L - dP_L/dA_a, so the centres give
    dP_L/dA_a (A - B)_b - iK_a B_b P_L. The wave vector moves by
    dK_b = -K_a, and dP_L/dK_b = -i <r_b>. The sum has no origin:
    dP_L/dA_a (A - B)_b + iK_a <(r - B)_b>.
    """
    return dp["lever"][a, b] + 1j * kv[:, a] * dp["moment"][b]


def claim_force_and_strain():
    dms = [to_k(b) for b in densities()]
    worst = {"force": 0.0, "strain": 0.0}
    size = {"force": 0.0, "strain": 0.0}
    sc = supercell(LAT)
    code = {
        what: [analytic(dms, rsh, what) for rsh in RSH_CASES]
        for what in ("force", "strain")
    }

    def compare(what, index, e):
        for c in range(len(RSH_CASES)):
            exact = e[c].imag / STEP
            worst[what] = max(worst[what], abs(exact - code[what][c][index]))
            size[what] = max(size[what], abs(exact))

    fixed = [(rsh, v_mix(sc, rsh)) for rsh in RSH_CASES]
    for at in range(2):
        for x in range(3):
            pos = POS.astype(complex)
            pos[at, x] += 1j * STEP
            compare("force", (at, x), exchange(BASIS, pos, LAT, KFRAC, dms, fixed))
    for a in range(3):
        for b in range(3):
            lat = strained(LAT, a, b, STEP)
            pos = strained(POS, a, b, STEP)
            cases = [(rsh, v_mix(supercell(lat), rsh)) for rsh in RSH_CASES]
            compare("strain", (a, b), exchange(BASIS, pos, lat, KFRAC, dms, cases))
    for what, claim in (("force", "rsh-force"), ("strain", "rsh-strain")):
        check(
            claim,
            worst[what] < 1e-10 and size[what] > 0.05,
            f"max |coded - exact| = {worst[what]:.1e} (largest {size[what]:.2f}), "
            f"{len(RSH_CASES)} functionals, two spins",
        )


def main():
    claim_kernel()
    claim_probe()
    claim_madelung_strain()
    claim_supercell()
    claim_force_and_strain()
    if FAILURES:
        print("FAILED: " + ", ".join(FAILURES))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
