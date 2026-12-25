#!/usr/bin/env python3
"""Proof of ferric-pbc's exchange-correlation energy on the periodic
atom-centred grid, its potential, and its force and strain derivatives.
Theory: `book/src/24-periodic/10-periodic-xc.md`.

Claims (each prints "(claim X)"; the script exits nonzero on a mismatch):

  cell-integral     In exact rational arithmetic, on a one-dimensional
        two-atom crystal: with the neighbour list of a point taken as every
        image atom within D of the POINT, sum_A int_R w_A f = int_cell f for
        an arbitrary lattice-periodic f, for the hard mask and for the
        tapered one. A D below the covering radius breaks it.

  ssf-support       With kappa = (1 + m)/(1 - m), nu(m) = 16/25: an atom at
        d_B >= kappa d_min carries no weight of its own (the triangle
        inequality R_BC <= d_B + d_C), yet dropping it from the list can still
        move the other weights, by 1.8e-3 at a collinear rational point; past
        kappa^2 d_min it cannot. kappa = 41/9 for equal radii, 9.6 when the
        size adjustment is clipped at 1/2.

  smoothing-slopes  Symbolically: SSF's g(nu) is odd, g(a) = 1,
        g'(a) = g''(a) = g'''(a) = 0 and g' = 35 (1 - m^2)^3/(16 a), m = nu/a;
        the taper f(t) = t^3 (10 - 15 t + 6 t^2), t = (D - d)/W has
        df/dd = -30 t^2 (1 - t)^2/W and is C2 at both ends;
        dnu/dmu = 1 - 2 a mu.

  weight-derivative On a triclinic three-atom crystal (one size adjustment
        clipped at 1/2), the coded prefix/suffix derivative of a partition
        weight with respect to every image atom equals the exact derivative,
        for SSF, Becke and the tapered SSF; the weights of all homes sum to 1.

  ao-variation      Symbolically, for a Hermitian D(k) and complex Bloch AOs
        on two atoms: the variation of rho and grad rho under an atom move is
        the one-sided sum -2 Re sum_{mu in A}, and the strain moments
        m1 = d_a chi (O - X)_b, m2 = d_i d_a chi (O - X)_b are the strain
        derivatives of chi and d_i chi at a point riding on its anchor O.

  vxc-bloch         dE_xc along a Hermitian change of D(k) equals
        (1/N_k) sum_k Re tr[V_xc(k) dD(k)] with the coded V_xc(k).

  xc-force          X1 (AO) + X3 (point) + X4 (weight) equals the exact
        derivative of E_xc at fixed D(k) for every atom, for the closed-shell
        and the spin-polarised GGA; the net force is zero on the atom grid.
        On a uniform grid X1 alone is the derivative.

  xc-strain         the AO moments plus the weight response equal the exact
        strain derivative, all nine components, on the atom grid (anchor =
        home atom, dW from the image list) and on the uniform grid (anchor =
        the point, dw = w delta_ab).

  tau-variation     Symbolically: one Cartesian term of
        tau = (1/2 N_k) sum D d_i phi (d_i phi)* varies by -1 Re sum_{mu in A}
        d_j d_i phi m^i under an atom move; the 1/2 cancels the doubling.

  mgga-vxc-bloch, mgga-force, mgga-strain
        the three claims above for a closed-shell functional of
        (rho, sigma, tau) and a polarised one with per-spin tau: V^tau(k),
        the X1 term with prefactor -1 (X3 and X4 unchanged), and the strain
        term from m2 with prefactor 1.

The model: a triclinic cell, three atoms, s and p Gaussians, a three-point
mesh that contains a k != -k pair, random Hermitian D(k), a few arbitrary
grid points per atom, and a made-up functional with every derivative nonzero.
The identities hold for any points, weights and functional, so none of these
has to be converged or physical.

Independent route: complex-step differentiation of the energy written from
its definition in real arithmetic (Bloch AOs as separate cosine and sine
sums). The step is 1e-30, so the derivative carries no truncation error, and
every neighbour list, image list and taper branch is chosen by the real part,
which is the frozen-index-set derivative the code computes.

Not covered: the density floor that switches the kernel off at tiny rho, the
AO extent screen, libxc itself, and a neighbour crossing the HARD mask D
(a jump, not a derivative).

Rust: crates/ferric-dft/src/becke.rs partition_weight_over_and_grad,
switched_weight; crates/ferric-pbc/src/dft.rs generate_points,
build_response_grid, build_strain_grid, eval_strain;
crates/ferric-pbc/src/grad.rs xc_gradient; crates/ferric-pbc/src/stress.rs
xc_stress; crates/ferric-pbc/src/kxcgrad.rs and kxcstress.rs (k-points).

For tau, additionally chunk_tau and add_vtau of kxcgrad.rs, kuxcgrad.rs and
kuxcstress.rs (per spin), gamma_mgga.rs (the 1x1x1 route).

Mutations (each turns the script red; the runner applies them):
  - the 1/2 of V^tau dropped (mgga-vxc-bloch), the tau force term with the
    density's prefactor -2 (mgga-force), the tau strain term doubled
    (mgga-strain);
  - the neighbour list chosen by distance from the cell's origin instead of
    from the point (cell-integral);
  - the slope of the size adjustment dropped (weight-derivative);
  - the home point's own motion left out of the weight derivative (xc-force);
  - the point-motion term X3 with the wrong sign (xc-force);
  - the cross term v_sab grad rho_b dropped from c^a (vxc-bloch, xc-force);
  - the strain anchor at the point instead of its home atom (xc-strain);
  - the volume response of the uniform grid's weight dropped (xc-strain).

Run: python3 scripts/pbc_xc_sympy.py   (about 20 s)
"""

import math
import sys
from fractions import Fraction as Fr

import numpy as np
import sympy as sp

FAILURES = []
STEP = 1e-30


def check(claim, ok, detail=""):
    tag = "ok" if ok else "FAIL"
    print(f"[{tag}] (claim {claim}){(': ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(claim)


# ----------------------------------------------------------------------------
# Partition functions, written once for floats, complex-step numbers and exact
# rationals. Branches read the real part only.
# ----------------------------------------------------------------------------
SSF_A = Fr(16, 25)


def re(x):
    return x.real if isinstance(x, complex | np.complexfloating) else x


def ssf(nu, a=None):
    a = float(SSF_A) if a is None else a
    if re(nu) <= -a:
        return -a / a  # -1, exact for a Fraction
    if re(nu) >= a:
        return a / a
    m = nu / a
    m2 = m * m
    return m * (35 + m2 * (-35 + m2 * (21 - 5 * m2))) / 16


def becke3(nu):
    for _ in range(3):
        nu = 0.5 * nu * (3 - nu * nu)
    return nu


def taper(d, cutoff, width):
    if width == 0:
        return 1 if re(d) <= cutoff else 0
    if re(d) <= cutoff - width:
        return 1
    if re(d) >= cutoff:
        return 0
    t = (cutoff - d) / width
    return t * t * t * (10 + t * (-15 + 6 * t))


def cell_functions(dist, sep, asym, pres, smooth):
    """P_B = f_B prod_{C != B} [1 - f_C (1 - s_BC)], s = (1 - g(nu))/2: the
    definition, by plain products."""
    n = len(dist)
    out = []
    for b in range(n):
        p = pres[b]
        for c in range(n):
            if b == c:
                continue
            mu = (dist[b] - dist[c]) / sep[b][c]
            nu = mu + asym[b][c] * (1 - mu * mu)
            s = (1 - smooth(nu)) / 2
            p = p * (1 - pres[c] * (1 - s))
        out.append(p)
    return out


# ----------------------------------------------------------------------------
# cell-integral: exact rationals on a 1D crystal
# ----------------------------------------------------------------------------
A1, ATOMS1, ASYM1 = Fr(4), [Fr(0), Fr(3, 2)], Fr(2, 7)  # covering radius 5/4


def weight_1d(home, r, cutoff, width):
    """w of the home-cell atom `home` at r, over the images within `cutoff`."""
    centre = r
    nb = [
        (a, x + n * A1)
        for a, x in enumerate(ATOMS1)
        for n in range(-4, 5)
        if abs(x + n * A1 - centre) <= cutoff
    ]
    if (home, ATOMS1[home]) not in nb:
        return Fr(0)
    h = nb.index((home, ATOMS1[home]))
    dist = [abs(r - x) for _, x in nb]
    sep = [[abs(x - y) for _, y in nb] for _, x in nb]
    asym = [
        [Fr(0) if a == b else (ASYM1 if a < b else -ASYM1) for b, _ in nb]
        for a, _ in nb
    ]
    pres = [taper(d, cutoff, width) for d in dist]
    p = cell_functions(dist, sep, asym, pres, lambda nu: ssf(nu, SSF_A))
    tot = sum(p)
    return Fr(p[h]) / tot if tot else Fr(0)


def cell_integral_defect(cutoff, width=Fr(0), per_cell=16):
    """sum_A sum_{r in R} w_A(r) f(r) - sum_{r in cell} f(r) on a point set
    commensurate with the lattice, f an arbitrary periodic table."""
    rng = np.random.default_rng(3)
    f = [Fr(int(x), 97) for x in rng.integers(-500, 500, per_cell)]
    h = A1 / per_cell
    total = Fr(0)
    for a, x in enumerate(ATOMS1):
        j0 = math.floor((x - cutoff) / h)
        for j in range(j0, j0 + int(2 * cutoff / h) + 3):
            r = (j + Fr(1, 3)) * h  # off every atom and every midpoint
            if abs(r - x) <= cutoff:
                total += weight_1d(a, r, cutoff, width) * f[j % per_cell]
    return total - sum(f)


def claim_cell_integral():
    hard = cell_integral_defect(Fr(5, 2))
    soft = cell_integral_defect(Fr(7, 2), Fr(1))
    short = cell_integral_defect(Fr(1))
    check(
        "cell-integral",
        hard == 0 and soft == 0 and short != 0,
        f"exact defect {hard} (hard D = 5/2), {soft} (taper 5/2..7/2); "
        f"{float(short):.2f} at D = 1 below the covering radius 5/4",
    )


def ssf_weights_line(atoms):
    """Exact SSF weights at r = 0 of equal-radius atoms on a line."""
    dist = [abs(x) for x in atoms]
    sep = [[abs(x - y) for y in atoms] for x in atoms]
    zero = [[Fr(0)] * len(atoms) for _ in atoms]
    p = cell_functions(dist, sep, zero, [1] * len(atoms), lambda nu: ssf(nu, SSF_A))
    return [x / sum(p) for x in p]


def claim_ssf_support():
    m = sp.symbols("m", real=True)
    edge = sp.Rational(16, 25)

    def kappa(adj):
        root = [
            x for x in sp.solve(m + adj * (1 - m**2) - edge, m) if -1 < float(x) < 1
        ]
        return sp.simplify((1 + root[0]) / (1 - root[0]))

    ok = kappa(0) == sp.Rational(41, 9)
    # The clipped adjustment is the worst case, and it is unfavourable at -1/2.
    ok &= abs(float(kappa(-sp.Rational(1, 2))) - 9.6) < 0.05
    ok &= float(kappa(sp.Rational(1, 2))) < 41 / 9
    # The root as `SsfReach::new` evaluates it (regular at adj = 0), and kappa > 1.
    for adj in (sp.Rational(-1, 2), sp.Rational(-1, 5), 0, sp.Rational(1, 2)):
        k = edge - adj
        root = 2 * k / (1 + sp.sqrt(1 - 4 * adj * k))
        ok &= sp.simplify(root + adj * (1 - root**2) - edge) == 0
        ok &= sp.simplify((1 + root) / (1 - root) - kappa(adj)) == 0
        ok &= float(kappa(adj)) > 1
    # d_C = 1 (nearest), d_E = 11/5, and B beyond kappa d_C = 41/9 = 4.556.
    near, other = Fr(-1), Fr(11, 5)
    without = ssf_weights_line([near, other])
    within = ssf_weights_line([near, other, Fr(-23, 5)])
    beyond = ssf_weights_line([near, other, -Fr(41, 9) * other])
    moved = abs(within[0] - without[0])
    ok &= within[2] == 0 and moved > Fr(1, 1000)
    ok &= beyond == without + [Fr(0)]
    check(
        "ssf-support",
        bool(ok),
        f"an atom at 4.6 d_min has weight {within[2]} and moves the nearest "
        f"atom's weight by {float(moved):.1e}; at kappa d_E the change is 0",
    )


# ----------------------------------------------------------------------------
# smoothing-slopes: symbolic
# ----------------------------------------------------------------------------
def claim_slopes():
    nu, a, d, cut, wid, mu, ac = sp.symbols("nu a d D W mu a_BC", positive=True)
    m = nu / a
    g = m * (35 - 35 * m**2 + 21 * m**4 - 5 * m**6) / 16
    ok = sp.simplify(sp.diff(g, nu) - 35 * (1 - m**2) ** 3 / (16 * a)) == 0
    ok &= sp.simplify(g.subs(nu, a)) == 1 and sp.simplify(g + g.subs(nu, -nu)) == 0
    ok &= all(sp.simplify(sp.diff(g, nu, k).subs(nu, a)) == 0 for k in (1, 2, 3))
    t = (cut - d) / wid
    f = t**3 * (10 - 15 * t + 6 * t**2)
    ok &= sp.simplify(sp.diff(f, d) + 30 * t**2 * (1 - t) ** 2 / wid) == 0
    ok &= sp.simplify(f.subs(d, cut)) == 0 and sp.simplify(f.subs(d, cut - wid)) == 1
    for k in (1, 2):
        fk = sp.diff(f, d, k)
        ok &= sp.simplify(fk.subs(d, cut)) == 0
        ok &= sp.simplify(fk.subs(d, cut - wid)) == 0
    ok &= sp.expand(sp.diff(mu + ac * (1 - mu**2), mu) - (1 - 2 * ac * mu)) == 0
    check("smoothing-slopes", bool(ok), "SSF, taper and size-adjustment slopes")


# ----------------------------------------------------------------------------
# The 3D model
# ----------------------------------------------------------------------------
LAT = np.array([[3.9, 0.0, 0.0], [0.4, 4.1, 0.0], [-0.3, 0.5, 4.3]])
POS = np.array([[0.2, 0.1, 0.3], [2.1, 1.7, 0.4], [1.3, 2.9, 2.6]])
RADII = [1.45, 0.35, 0.70]  # Li, H, C: Li-H is clipped at 1/2, C-H is not
NAT = len(POS)
KFRAC = np.array([[0, 0, 0], [0.25, 0, 1 / 3], [-0.25, 0, -1 / 3]])
NK = len(KFRAC)
# (atom, exponent, None for s or the Cartesian axis of p)
BASIS = [(0, 0.9, None), (0, 0.7, 0), (0, 0.7, 2), (1, 0.8, None), (2, 0.6, None)]
BASIS += [(2, 0.75, 1)]
NAO = len(BASIS)
AT = np.array([b[0] for b in BASIS])
_R = np.arange(-3, 4)
NL = np.array(np.meshgrid(_R, _R, _R, indexing="ij")).reshape(3, -1).T
PHASE = 2 * math.pi * (KFRAC @ NL.T)  # k.L, strain invariant
CUT = 4.6  # above the covering radius of this crystal (checked by the sum rule)
RNG = np.random.default_rng(11)
OFFSETS = [RNG.uniform(-1.1, 1.1, (5, 3)) for _ in range(NAT)]
WRL = [RNG.uniform(0.4, 1.3, 5) for _ in range(NAT)]
UFRAC = RNG.uniform(0, 1, (9, 3))  # the uniform-grid case: fixed fractional
CLOSED, POLAR = "closed", "polarised"
CLOSED_TAU, POLAR_TAU = "closed tau", "polarised tau"
TAU_KINDS = (CLOSED_TAU, POLAR_TAU)
UNIFORM = "uniform"


def asym_of(b, c):
    chi = RADII[b] / RADII[c]
    u = (chi - 1) / (chi + 1)
    return min(0.5, max(-0.5, u / (u * u - 1)))


def norm(v):
    return np.sqrt((v * v).sum(axis=-1))  # analytic: valid for a complex step


def neighbours(pos, lat, r, cutoff):
    """(cell atom, image position) of every image within cutoff of the point."""
    img = pos[:, None, :] + (NL @ lat)[None, :, :]
    d = norm(r - img)
    return [
        (a, img[a, il])
        for a in range(NAT)
        for il in range(len(NL))
        if d[a, il].real <= cutoff
    ]


def raw_weight(kind, nb, home, r, cutoff):
    """The partition weight from its definition (energy side)."""
    x = np.array([p for _, p in nb])
    dist = norm(r - x)
    sep = norm(x[:, None, :] - x[None, :, :])
    asym = [[asym_of(a, c) if a != c else 0.0 for c, _ in nb] for a, _ in nb]
    width = 1.3 if kind == "taper" else 0.0
    pres = [taper(d, cutoff, width) for d in dist]
    p = cell_functions(dist, sep, asym, pres, becke3 if kind == "becke" else ssf)
    return p[home] / sum(p)


def weight_and_grad(kind, nb, home, r, cutoff):
    """becke.rs: w and dw/dX_k at fixed r, by prefix and suffix products."""
    n = len(nb)
    x = np.array([p for _, p in nb]).real
    d = norm(r - x)
    u = (r - x) / d[:, None]
    f, fp = np.ones(n), np.zeros(n)
    if kind == "taper":
        width = 1.3
        t = np.clip((cutoff - d) / width, 0, 1)
        f = t**3 * (10 - 15 * t + 6 * t * t)
        fp = -30 * t**2 * (1 - t) ** 2 / width
    pcell, dsum, dhome = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3))
    for b in range(n):
        tb, dt, mus, rbc, oms = (np.ones(n), np.zeros(n), np.zeros(n), *np.ones((2, n)))
        for c in range(n):
            if b == c:
                continue
            rbc[c] = norm(x[b] - x[c])
            mu = (d[b] - d[c]) / rbc[c]
            ac = asym_of(nb[b][0], nb[c][0]) if nb[b][0] != nb[c][0] else 0.0
            nu = mu + ac * (1 - mu * mu)
            if kind == "becke":
                g, gp = nu, 1.0
                for _ in range(3):
                    gp *= 1.5 * (1 - g * g)
                    g = 0.5 * g * (3 - g * g)
            else:
                a = float(SSF_A)
                g = ssf(nu)
                gp = 0.0 if abs(nu) >= a else 35 * (1 - (nu / a) ** 2) ** 3 / (16 * a)
            size_slope = 1 - 2 * ac * mu
            s = 0.5 * (1 - g)
            tb[c] = 1 - f[c] * (1 - s)
            dt[c] = f[c] * (-0.5 * gp * size_slope)
            mus[c], oms[c] = mu, 1 - s
        pre = np.concatenate(([1.0], np.cumprod(tb)[:-1]))
        suf = np.concatenate((np.cumprod(tb[::-1])[::-1][1:], [1.0]))
        pcell[b] = f[b] * tb.prod()
        dp = np.zeros((n, 3))
        dp[b] -= fp[b] * u[b] * tb.prod()
        for c in range(n):
            if b == c:
                continue
            coef = f[b] * pre[c] * suf[c]
            me = mus[c] * (x[b] - x[c]) / rbc[c]
            dp[b] -= coef * dt[c] / rbc[c] * (u[b] + me)
            dp[c] += coef * dt[c] / rbc[c] * (u[c] + me)
            dp[c] += coef * oms[c] * fp[c] * u[c]
        dsum += dp
        if b == home:
            dhome = dp
    w = pcell[home] / pcell.sum()
    return w, (dhome - w * dsum) / pcell.sum()


def home_index(nb, pos, home):
    return next(
        i for i, (a, p) in enumerate(nb) if a == home and np.allclose(p, pos[home])
    )


def claim_weights():
    worst, sums, scale = 0.0, 0.0, 0.0
    for kind in ("ssf", "becke", "taper"):
        cutoff = CUT + (1.3 if kind == "taper" else 0.0)
        for home in range(NAT):
            for off in OFFSETS[home][:3]:
                r = POS[home] + off
                nb = neighbours(POS, LAT, r, cutoff)
                h = home_index(nb, POS, home)
                _, dw = weight_and_grad(kind, nb, h, r, cutoff)
                ws = [raw_weight(kind, nb, i, r, cutoff) for i in range(len(nb))]
                sums = max(sums, abs(sum(ws) - 1))
                scale = max(scale, np.abs(dw).max())
                for k in range(len(nb)):
                    if kind != "ssf" and k % 4 and k != h:
                        continue  # a sample of the images is enough here
                    for c in range(3):
                        sh = [(a, p.astype(complex)) for a, p in nb]
                        sh[k][1][c] += 1j * STEP
                        ex = raw_weight(kind, sh, h, r, cutoff).imag / STEP
                        worst = max(worst, abs(ex - dw[k, c]))
    check(
        "weight-derivative",
        worst < 1e-12 and sums < 1e-12 and scale > 0.1,
        f"max |coded - exact| = {worst:.1e} (largest {scale:.2f}); "
        f"|sum of weights - 1| = {sums:.1e}",
    )


# ----------------------------------------------------------------------------
# ao-variation: symbolic
# ----------------------------------------------------------------------------
def claim_ao_variation():
    # Two Bloch AOs, mu = 0 on the moved atom and mu = 1 elsewhere.
    def cx(name):
        return sp.symbols(f"{name}r", real=True) + sp.I * sp.symbols(
            f"{name}i", real=True
        )

    phi = [cx("p0"), cx("p1")]
    di = [cx("i0"), cx("i1")]  # d_i phi
    dj = cx("j0")  # d_j phi_0
    dij = cx("ij0")  # d_i d_j phi_0
    d00, d11 = sp.symbols("d00 d11", real=True)
    d01 = cx("d01")
    dm = sp.Matrix([[d00, d01], [sp.conjugate(d01), d11]])
    eps = sp.symbols("epsilon", real=True)
    ph = [phi[0] - eps * dj, phi[1]]  # an atom move: phi -> phi - eps d_j phi
    dph = [di[0] - eps * dij, di[1]]

    def bil(x, y):
        return sum(
            dm[m, n] * x[m] * sp.conjugate(y[n]) for m in range(2) for n in range(2)
        )

    p0 = sum(dm[0, n] * sp.conjugate(phi[n]) for n in range(2))
    m0 = sum(dm[0, n] * sp.conjugate(di[n]) for n in range(2))
    drho = sp.diff(sp.expand(bil(ph, ph)), eps).subs(eps, 0)
    dtau = sp.diff(sp.expand(bil(dph, dph)) / 2, eps).subs(eps, 0)
    dgrad = sp.diff(sp.expand(2 * sp.re(sp.expand(bil(dph, ph)))), eps).subs(eps, 0)
    ok = sp.expand(drho + 2 * sp.re(sp.expand(dj * p0))) == 0
    ok &= sp.expand(dgrad + 2 * sp.re(sp.expand(dij * p0 + dj * m0))) == 0
    tau_ok = sp.expand(dtau + sp.re(sp.expand(dij * m0))) == 0
    check("tau-variation", bool(tau_ok), "one Cartesian term: -1 Re, not -2")
    # Strain moments on an explicit p-type Gaussian.
    al = sp.Rational(7, 10)
    e = sp.Matrix(3, 3, sp.symbols("e:9", real=True))
    o = sp.Matrix([sp.Rational(1, 3), sp.Rational(-1, 5), sp.Rational(1, 7)])
    dl = sp.Matrix([sp.Rational(2, 5), sp.Rational(1, 4), sp.Rational(-1, 6)])
    xl = sp.Matrix([sp.Rational(3, 2), sp.Rational(-4, 3), sp.Rational(5, 4)])
    y = sp.Matrix(sp.symbols("y:3", real=True))
    chi = y[1] * sp.exp(-al * y.dot(y))
    at = (sp.eye(3) + e) * o + dl - (sp.eye(3) + e) * xl
    here = dict(zip(y, o + dl - xl))
    zero = dict.fromkeys(e, 0)
    for fun in (chi, sp.diff(chi, y[0])):
        strained = fun.subs(dict(zip(y, at)), simultaneous=True)
        for a in range(3):
            for b in range(3):
                lhs = sp.diff(strained, e[a, b]).subs(zero)
                rhs = sp.diff(fun, y[a]).subs(here) * (o - xl)[b]
                ok &= sp.simplify(lhs - rhs) == 0
    check("ao-variation", bool(ok), "one-sided sums with -2 Re; moments m1 and m2")


# ----------------------------------------------------------------------------
# The functional: made up, every derivative nonzero, not spin symmetric
# ----------------------------------------------------------------------------
def make_functional():
    ra, rb, saa, sab, sbb = sp.symbols("ra rb saa sab sbb", positive=True)
    q = sp.Rational
    ec = -(ra ** q(4, 3)) * (1 + saa / (5 + saa + ra**2))
    ep = -(ra ** q(4, 3)) * (1 + saa / (7 + saa + rb))
    ep += -(rb ** q(4, 3)) * (1 + sbb / (6 + sbb))
    ep += q(3, 10) * sab * ra / (2 + rb) - q(1, 5) * ra * rb / (1 + ra + rb)
    cv, pv = (ra, saa), (ra, rb, saa, sab, sbb)
    ta, tb = sp.symbols("ta tb", positive=True)
    # tau enters through rho- and sigma-dependent factors, with a cross-spin
    # term, so every mixed derivative is nonzero.
    ect = ec + q(1, 4) * ta * ra / (1 + ra) - ta**2 / (3 + ta + saa)
    ept = ep + q(1, 4) * ta * ra / (1 + ra) - q(1, 3) * tb * rb / (2 + rb + sbb)
    ept += q(1, 6) * ta * tb / (1 + ta + saa)
    forms = {
        CLOSED: (ec, cv),
        POLAR: (ep, pv),
        CLOSED_TAU: (ect, (*cv, ta)),
        POLAR_TAU: (ept, (*pv, ta, tb)),
    }
    return {
        kind: sp.lambdify(v, [f] + [sp.diff(f, x) for x in v], "numpy")
        for kind, (f, v) in forms.items()
    }


FUNC = make_functional()


def random_densities(nspin, seed=5):
    """D_s(k): Hermitian, positive, with D(-k) = D(k)* for the +-k pair."""
    rng = np.random.default_rng(seed)
    out = []
    for s in range(nspin):
        x0 = rng.standard_normal((NAO, 3))
        x1 = rng.standard_normal((NAO, 3)) + 1j * rng.standard_normal((NAO, 3))
        sc = 0.10 * (1 + 0.6 * s)
        d1 = sc * x1 @ x1.conj().T
        out.append([sc * (x0 @ x0.T).astype(complex), d1, d1.conj()])
    return out


# ----------------------------------------------------------------------------
# Energy side: real arithmetic, complex step
# ----------------------------------------------------------------------------
def shell(x, alpha, ax, order):
    """chi, grad (3,..) and Hessian (3,3,..) of an s or p_ax Gaussian at x."""
    e = np.exp(-alpha * (x * x).sum(axis=-1))
    xs = [x[..., c] for c in range(3)]
    dlt = np.eye(3)
    if ax is None:
        val = e
        g = [-2 * alpha * xs[a] * e for a in range(3)]
        if order < 2:
            return val, g, None
        h = [
            [(4 * alpha**2 * xs[a] * xs[b] - 2 * alpha * dlt[a, b]) * e for b in _3]
            for a in _3
        ]
        return val, g, h
    xc = xs[ax]
    val = xc * e
    g = [(dlt[a, ax] - 2 * alpha * xs[a] * xc) * e for a in range(3)]
    if order < 2:
        return val, g, None
    h = [
        [
            (
                4 * alpha**2 * xs[a] * xs[b] * xc
                - 2 * alpha * (dlt[a, b] * xc + dlt[a, ax] * xs[b] + dlt[b, ax] * xs[a])
            )
            * e
            for b in _3
        ]
        for a in _3
    ]
    return val, g, h


_3 = range(3)


def energy_grid(pos, lat, gridkind):
    """(points, weights) from the definition, differentiable by complex step."""
    if gridkind == UNIFORM:
        vol = _det3(lat)
        return UFRAC @ lat, np.full(len(UFRAC), vol / len(UFRAC))
    pts, wts = [], []
    for home in range(NAT):
        for off, wrl in zip(OFFSETS[home], WRL[home]):
            r = pos[home] + off
            nb = neighbours(pos, lat, r, CUT)
            h = home_index(nb, pos, home)
            pts.append(r)
            wts.append(wrl * raw_weight("ssf", nb, h, r, CUT))
    return np.array(pts), np.array(wts)


def _det3(m):
    return (
        m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1])
        - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
        + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0])
    )


def energy(pos, lat, dms, spin, gridkind="atom", ddm=None):
    """E_xc = sum_g w_g e(rho, sigma). Bloch AOs enter as separate cosine and
    sine sums, so the imaginary unit is free to carry the step. ddm adds
    i*STEP times a Hermitian change of D(k)."""
    pts, wts = energy_grid(pos, lat, gridkind)
    trans = NL @ lat
    cos, sin = np.cos(PHASE), np.sin(PHASE)
    npt = len(pts)
    # v[part][k][q][mu, g], q = 0 value, 1..3 gradient
    vals = np.zeros((2, NK, 4, NAO, npt), complex)
    for m, (at, al, ax) in enumerate(BASIS):
        x = pts[:, None, :] - (pos[at] + trans)[None, :, :]
        v, g, _ = shell(x, al, ax, 1)
        for q, f in enumerate([v, *g]):
            vals[0, :, q, m] = (f @ cos.T).T
            vals[1, :, q, m] = (f @ sin.T).T
    rho, grad, tau = [], [], []
    for s, dk in enumerate(dms):
        r, gr = np.zeros(npt, complex), np.zeros((3, npt), complex)
        t = np.zeros(npt, complex)
        for k in range(NK):
            dr, di = dk[k].real.astype(complex), dk[k].imag.astype(complex)
            if ddm is not None:
                dr = dr + 1j * STEP * ddm[s][k].real
                di = di + 1j * STEP * ddm[s][k].imag
            c, z = vals[0, k], vals[1, k]

            # Re[(dr + i di)_mn (c + i z)_m (c' - i z')_n]
            def bil(q1, q2, c=c, z=z, dr=dr, di=di):
                return (
                    np.einsum("mn,mg,ng->g", dr, c[q1], c[q2], optimize=True)
                    + np.einsum("mn,mg,ng->g", dr, z[q1], z[q2], optimize=True)
                    - (
                        np.einsum("mn,mg,ng->g", di, z[q1], c[q2], optimize=True)
                        - np.einsum("mn,mg,ng->g", di, c[q1], z[q2], optimize=True)
                    )
                )

            r += bil(0, 0) / NK
            for i in _3:
                gr[i] += (bil(i + 1, 0) + bil(0, i + 1)) / NK
                t += 0.5 * bil(i + 1, i + 1) / NK
        rho.append(r)
        grad.append(gr)
        tau.append(t)
    return np.sum(wts * _eps(spin, rho, grad, tau)[0])


def _eps(spin, rho, grad, tau):
    """[e, de/drho.., de/dsigma.., de/dtau..] at every point."""
    ts = tau if spin in TAU_KINDS else []

    def dot(x, y):
        return (x * y).sum(axis=0)

    if len(rho) == 1:
        return FUNC[spin](rho[0], dot(grad[0], grad[0]), *ts)
    sig = [dot(grad[0], grad[0]), dot(grad[0], grad[1]), dot(grad[1], grad[1])]
    return FUNC[spin](rho[0], rho[1], *sig, *ts)


# ----------------------------------------------------------------------------
# Analytic side: the coded formulas, complex Bloch AOs
# ----------------------------------------------------------------------------
def analytic_grid(gridkind):
    """points, weights, home atoms, dW/dR_A (g, A, 3), dW/deps (g, 3, 3) and
    the strain anchors: build_response_grid and build_strain_grid."""
    if gridkind == UNIFORM:
        pts = UFRAC @ LAT
        w = np.full(len(pts), _det3(LAT) / len(pts))
        volume_response = np.eye(3)
        return pts, w, None, None, w[:, None, None] * volume_response, pts.copy()
    pts, wts, homes, dwr, dwe, anch = [], [], [], [], [], []
    for home in range(NAT):
        for off, wrl in zip(OFFSETS[home], WRL[home]):
            r = POS[home] + off
            nb = neighbours(POS, LAT, r, CUT)
            h = home_index(nb, POS, home)
            w, dw = weight_and_grad("ssf", nb, h, r, CUT)
            fold = np.zeros((NAT, 3))
            strain = np.zeros((3, 3))
            for (at, x), dk in zip(nb, dw):
                fold[at] += wrl * dk
                strain += wrl * np.outer(dk, x - POS[home])
            fold[home] -= wrl * dw.sum(axis=0)
            pts.append(r)
            wts.append(wrl * w)
            homes.append(home)
            dwr.append(fold)
            dwe.append(strain)
            anch.append(POS[home])
    return tuple(map(np.array, (pts, wts, homes, dwr, dwe, anch)))


def bloch_aos(pts, anchors):
    """phi, d phi, dd phi and the strain moments m1, m2 for every k."""
    trans, phase = NL @ LAT, np.exp(1j * PHASE)
    ng = len(pts)
    phi = np.zeros((NK, NAO, ng), complex)
    d1 = np.zeros((NK, 3, NAO, ng), complex)
    d2 = np.zeros((NK, 3, 3, NAO, ng), complex)
    m1 = np.zeros((NK, 3, 3, NAO, ng), complex)
    m2 = np.zeros((NK, 3, 3, 3, NAO, ng), complex)
    for m, (at, al, ax) in enumerate(BASIS):
        c = POS[at] + trans
        v, g, h = shell(pts[:, None, :] - c[None, :, :], al, ax, 2)
        rel = anchors[:, None, :] - c[None, :, :]
        phi[:, m] = (v @ phase.T).T
        for a in _3:
            d1[:, a, m] = (g[a] @ phase.T).T
            for b in _3:
                d2[:, a, b, m] = (h[a][b] @ phase.T).T
                m1[:, a, b, m] = ((g[a] * rel[..., b]) @ phase.T).T
                for i in _3:
                    m2[:, i, a, b, m] = ((h[i][a] * rel[..., b]) @ phase.T).T
    return phi, d1, d2, m1, m2


def analytic(dms, spin, gridkind="atom"):
    """V_s(k), the force pieces X1, X3, X4 and the strain pieces."""
    pts, wts, homes, dwr, dwe, anchors = analytic_grid(gridkind)
    phi, d1, d2, m1, m2 = bloch_aos(pts, anchors)
    ng = len(pts)
    pk = [[d @ phi[k].conj() for k, d in enumerate(dk)] for dk in dms]
    mk = [
        [np.array([d @ d1[k, i].conj() for i in _3]) for k, d in enumerate(dk)]
        for dk in dms
    ]
    rho = [sum((phi[k] * p[k]).sum(0).real for k in range(NK)) / NK for p in pk]
    grad = [
        sum(2 * (d1[k] * p[k][None]).sum(1).real for k in range(NK)) / NK for p in pk
    ]
    tau = [
        sum(0.5 * (d1[k] * m[k]).sum((0, 1)).real for k in range(NK)) / NK for m in mk
    ]
    ker = _eps(spin, rho, grad, tau)
    eps = ker[0]
    vt = ker[len(ker) - len(dms) :] if spin in TAU_KINDS else None
    if len(dms) == 1:
        vr, cv = [ker[1]], [2 * ker[2] * grad[0]]
    else:
        vr = [ker[1], ker[2]]
        cv = [
            2 * ker[3] * grad[0] + ker[4] * grad[1],
            2 * ker[5] * grad[1] + ker[4] * grad[0],
        ]
    vxc, a_pt, strain_ao = [], np.zeros((ng, NAT, 3)), np.zeros((3, 3))
    for s in range(len(dms)):
        vs = []
        for k in range(NK):
            v = (phi[k].conj() * (wts * vr[s])) @ phi[k].T
            for i in _3:
                h = (phi[k].conj() * (wts * cv[s][i])) @ d1[k, i].T
                v = v + h + h.conj().T
                if vt is not None:
                    v = v + (d1[k, i].conj() * (0.5 * wts * vt[s])) @ d1[k, i].T
            vs.append(v)
            p, md = pk[s][k], mk[s][k]
            for j in _3:
                t = vr[s] * d1[k, j] * p
                for i in _3:
                    t = t + cv[s][i] * (d2[k, j, i] * p + d1[k, j] * md[i])
                for mu in range(NAO):
                    a_pt[:, AT[mu], j] += -2 / NK * wts * t[mu].real
                if vt is not None:
                    t = sum(d2[k, j, i] * md[i] for i in _3)
                    for mu in range(NAO):
                        a_pt[:, AT[mu], j] += -1 / NK * wts * vt[s] * t[mu].real
            for a in _3:
                for b in _3:
                    t = vr[s] * m1[k, a, b] * p
                    for i in _3:
                        t = t + cv[s][i] * (m2[k, i, a, b] * p + m1[k, a, b] * md[i])
                    strain_ao[a, b] += 2 / NK * np.sum(wts * t.sum(0).real)
                    if vt is not None:
                        t = sum(m2[k, i, a, b] * md[i] for i in _3)
                        strain_ao[a, b] += 1 / NK * np.sum(wts * vt[s] * t.sum(0).real)
        vxc.append(vs)
    x1 = a_pt.sum(axis=0)
    x3, x4 = np.zeros((NAT, 3)), np.zeros((NAT, 3))
    if gridkind != UNIFORM:
        for g in range(ng):
            x3[homes[g]] -= a_pt[g].sum(axis=0)
        x4 = np.einsum("g,gac->ac", eps, dwr)
    strain_w = np.einsum("g,gab->ab", eps, dwe)
    return {"v": vxc, "x1": x1, "x3": x3, "x4": x4, "sao": strain_ao, "sw": strain_w}


# ----------------------------------------------------------------------------
# Claims on the full model
# ----------------------------------------------------------------------------
CASES = [(CLOSED, 1), (POLAR, 2)]
TAU_CASES = [(CLOSED_TAU, 1), (POLAR_TAU, 2)]


def claim_vxc(name="vxc-bloch", cases=CASES):
    worst, scale = 0.0, 0.0
    rng = np.random.default_rng(29)
    for spin, ns in cases:
        dms = random_densities(ns)
        out = analytic(dms, spin)
        for s in range(ns):
            ddm = [[np.zeros((NAO, NAO), complex) for _ in range(NK)] for _ in dms]
            for k in range(NK):
                x = rng.standard_normal((2, NAO, NAO))
                x = x[0] + 1j * x[1]
                ddm[s][k] = x + x.conj().T
            exact = energy(POS, LAT, dms, spin, ddm=ddm).imag / STEP
            coded = (
                sum(np.trace(out["v"][s][k] @ ddm[s][k]).real for k in range(NK)) / NK
            )
            worst, scale = max(worst, abs(exact - coded)), max(scale, abs(exact))
    check(
        name,
        worst < 1e-11 * max(1, scale) and scale > 0.1,
        f"max |Re tr[V dD]/N_k - exact| = {worst:.1e} (largest {scale:.2f})",
    )


def claim_force(name="xc-force", cases=CASES):
    worst, scale, net, resp = 0.0, 0.0, 0.0, 0.0
    for spin, ns in cases:
        dms = random_densities(ns)
        for grid in ("atom", UNIFORM):
            out = analytic(dms, spin, grid)
            tot = out["x1"] + out["x3"] + out["x4"]
            for a in range(NAT):
                for c in _3:
                    pos = POS.astype(complex)
                    pos[a, c] += 1j * STEP
                    exact = energy(pos, LAT, dms, spin, grid).imag / STEP
                    worst = max(worst, abs(exact - tot[a, c]))
                    scale = max(scale, abs(exact))
            if grid == "atom":
                net = max(net, np.abs(tot.sum(axis=0)).max())
                resp = max(resp, np.abs(out["x3"] + out["x4"]).max())
    check(
        name,
        worst < 1e-11 * max(1, scale) and net < 1e-11 and resp > 0.1,
        f"max |X1 + X3 + X4 - exact| = {worst:.1e} (largest {scale:.2f}, grid "
        f"response {resp:.2f}); net force {net:.1e}",
    )


def claim_strain(name="xc-strain", cases=CASES):
    worst, scale = 0.0, 0.0
    for spin, ns in cases:
        dms = random_densities(ns)
        for grid in ("atom", UNIFORM):
            out = analytic(dms, spin, grid)
            tot = out["sao"] + out["sw"]
            for a in _3:
                for b in _3:
                    f = np.eye(3, dtype=complex)
                    f[a, b] += 1j * STEP
                    exact = energy(POS @ f.T, LAT @ f.T, dms, spin, grid).imag / STEP
                    worst = max(worst, abs(exact - tot[a, b]))
                    scale = max(scale, abs(exact))
    check(
        name,
        worst < 1e-11 * max(1, scale) and scale > 0.1,
        f"max |AO moments + weight response - exact| = {worst:.1e} "
        f"(largest {scale:.2f}), nine components, both grids",
    )


def main():
    claim_cell_integral()
    claim_ssf_support()
    claim_slopes()
    claim_weights()
    claim_ao_variation()
    claim_vxc()
    claim_force()
    claim_strain()
    claim_vxc("mgga-vxc-bloch", TAU_CASES)
    claim_force("mgga-force", TAU_CASES)
    claim_strain("mgga-strain", TAU_CASES)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
