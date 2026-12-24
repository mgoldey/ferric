#!/usr/bin/env python3
"""Sympy/mpmath checks of the Tkatchenko-Scheffler volume-ratio scaling.

Theory: `book/src/25-dispersion/02-casimir-polder-c6.md#casimir-polder-c6-volume-ratio`.
Code: crates/ferric-rpa/src/dispersion/mbd.rs (ts_atom_params),
dispersion/mbd_rsscs.rs (ts_params_from_volume_ratios), property_bundle.rs
(ts_volume_ratios), dispersion/mbd_scf.rs (live_free_atom_volume_with) and
ferric-scf/src/properties/slater_proatom.rs (SlaterProatom::single). Every
check prints "FAIL [<name>]" when it fails, and the script exits nonzero if any
did.

Notation (atomic units). v = int rho l^3, x = v/v_free, alpha = x alpha_free,
C6 = x^2 C6_free, R = x^(1/3) R_free, omega = 4 C6/(3 alpha^2),
w = p/(p + eps) with eps = 1e-12 and p the proatom density.

  1  volume-scales-as-cube (sympy): stretching a density by s at fixed norm
     multiplies v by s^3, so a length goes as x^(1/3).
  2  frequency-unchanged (sympy): the coded omega does not depend on x, and
     with that pole the Casimir-Polder integral of atoms A and B is
     x_A x_B C6_AB,free.
  3  combination-rule (sympy): the same integral written with homonuclear
     coefficients and polarizabilities, 2 C_A C_B/(a_B C_A/a_A + a_A C_B/a_B).
  4  hydrogenic-exponent (sympy): for the one-electron ion of charge Z,
     alpha = 9/(2 Z^4) (first-order function verified in the Schroedinger
     equation) and v = 15/(2 Z^3), so alpha goes as v^(4/3): the linear law is
     a model, not an identity.
  5  slater-norm (sympy): the coded single Slater proatom holds Z electrons.
  6  isolated-atom-floor (mpmath): for the exact hydrogen density the ratio of
     an isolated atom is int w_scf rho l^3 / int w_slater rho l^3. It is 1
     without the floor. With the coded floor and the coded hydrogen Slater
     exponent it is 1.0086, because p falls below eps at 6.79 Bohr. Cutting
     the volume sharply there loses Gamma(6, 2 r)/Gamma(6), the same size.

Mutations (each turns the named check red):
  - C6 scaled by x instead of x^2                      [frequency-unchanged]
  - the volume weight l^3 as l^2                       [volume-scales-as-cube]
  - the first-order function without its r^2/2 term    [hydrogenic-exponent]
  - the floor 1e-12 as 1e-60                           [isolated-atom-floor]

Run: python3 scripts/ts_volume_ratio_sympy.py  (needs sympy, mpmath)
"""

import sys

import mpmath as mp
import sympy as sp

FAILED = []
MOMENT = 3  # v = int rho l^MOMENT
EPS = mp.mpf("1e-12")  # the floor of the Hirshfeld weight
R_BS_H = mp.mpf("0.25") / mp.mpf("0.529177210903")  # slater_xi_for_z(1) = 1/R


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILED.append(name)


def ts_atom_params(alpha_free, c6_free, x):
    """mbd.rs ts_atom_params, away from its 1e-8 floor on alpha."""
    alpha = x * alpha_free
    c6 = x * x * c6_free
    omega = sp.Rational(4, 3) * c6 / alpha**2
    return alpha, omega


def radial(f, r):
    return sp.integrate(sp.expand(4 * sp.pi * r**2 * f), (r, 0, sp.oo))


def scaling():
    r, s, a = sp.symbols("r s a", positive=True)
    ok = True
    for n in range(4):  # any density is a limit of such sums
        rho = r**n * sp.exp(-a * r)
        stretched = rho.subs(r, r / s) / s**3
        ok = ok and sp.simplify(radial(stretched, r) - radial(rho, r)) == 0
        v0, v1 = radial(rho * r**MOMENT, r), radial(stretched * r**MOMENT, r)
        ok = ok and sp.simplify(v1 / v0 - s**3) == 0
    check("volume-scales-as-cube", ok)


def poles():
    a1, a2, c1, c2, x1, x2, u = sp.symbols("a1 a2 c1 c2 x1 x2 u", positive=True)
    w1, w2 = sp.symbols("w1 w2", positive=True)
    (al1, om1), (al2, om2) = ts_atom_params(a1, c1, x1), ts_atom_params(a2, c2, x2)
    fixed = sp.simplify(sp.diff(om1, x1)) == 0
    integral = sp.integrate(
        sp.apart(w1**2 * w2**2 / ((w1**2 + u**2) * (w2**2 + u**2)), u), (u, 0, sp.oo)
    )
    london = sp.simplify(3 / sp.pi * integral)

    def c6(p, q, op, oq):
        return p * q * london.subs({w1: op, w2: oq})

    free = c6(a1, a2, om1.subs(x1, 1), om2.subs(x2, 1))
    pair = c6(al1, al2, om1, om2)
    check(
        "frequency-unchanged",
        fixed and sp.simplify(pair - x1 * x2 * free) == 0,
        "C6_AB = x_A x_B C6_AB,free",
    )
    ca, cb = x1**2 * c1, x2**2 * c2
    rule = 2 * ca * cb / (al2 / al1 * ca + al1 / al2 * cb)
    check("combination-rule", sp.simplify(pair - rule) == 0)


def hydrogenic():
    r, z = sp.symbols("r Z", positive=True)
    c = sp.Symbol("c")  # cos(theta)
    phi0 = sp.sqrt(z**3 / sp.pi) * sp.exp(-z * r)
    # First-order function in a unit field along z, perturbation +r cos(theta).
    g = -(r / z**2 + r**2 / (2 * z)) * phi0
    h_g = -(sp.diff(r * g, r, 2) / r - 2 * g / r**2) / 2 - z / r * g
    residual = sp.simplify((h_g + z**2 / 2 * g + r * phi0) / phi0)
    angular = sp.integrate(c**2, (c, -1, 1)) / 2
    alpha = sp.simplify(-2 * angular * radial(phi0 * r * g, r))
    vol = sp.simplify(radial(phi0**2 * r**3, r))
    power = sp.simplify(alpha / vol ** sp.Rational(4, 3))
    ok = (
        residual == 0
        and alpha == sp.Rational(9, 2) / z**4
        and vol == sp.Rational(15, 2) / z**3
        and sp.diff(power, z) == 0
    )
    check("hydrogenic-exponent", ok, f"alpha {alpha}, v {vol}")

    xi, q = sp.symbols("xi q", positive=True)
    slater = q * xi**3 / sp.pi * sp.exp(-2 * xi * r)
    check("slater-norm", sp.simplify(radial(slater, r) - q) == 0)


def floor():
    mp.mp.dps = 25
    xi = 1 / R_BS_H

    def volume(p):
        def f(r):
            weight = p(r) / (p(r) + EPS)
            return 4 * mp.pi * r**5 * mp.exp(-2 * r) / mp.pi * weight

        return mp.quad(f, [0, 2, 4, 6, 7, 8, 10, 13, 14, 16, 20, 30, 60])

    v_scf = volume(lambda r: mp.exp(-2 * r) / mp.pi)
    v_slater = volume(lambda r: xi**3 / mp.pi * mp.exp(-2 * xi * r))
    radius = mp.log(xi**3 / (mp.pi * EPS)) / (2 * xi)
    ratio = v_scf / v_slater
    sharp = mp.gammainc(6, 2 * radius) / mp.gamma(6)  # closed form, sharp cut
    lost = 1 - v_slater / v_scf
    check(
        "isolated-atom-floor",
        abs(v_scf - 7.5) < 1e-4
        and abs(ratio - mp.mpf("1.0086")) < 1e-4
        and sharp < lost < 1.3 * sharp,
        f"lost {float(lost):.5f}, sharp cut {float(sharp):.5f}, v_scf {float(v_scf):.6f}, v_slater {float(v_slater):.6f}, "
        f"ratio {float(ratio):.6f}, p = eps at {float(radius):.2f} Bohr",
    )


if __name__ == "__main__":
    scaling()
    poles()
    hydrogenic()
    floor()
    if FAILED:
        print(f"\n{len(FAILED)} check(s) failed: {FAILED}")
        sys.exit(1)
    print("\nthe TS volume scaling holds; the isolated hydrogen ratio is not 1")
