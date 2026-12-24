#!/usr/bin/env python3
"""Sympy/mpmath checks of the Tkatchenko-Scheffler volume-ratio scaling.

Theory: `book/src/25-dispersion/02-casimir-polder-c6.md#casimir-polder-c6-volume-ratio`.
Code: crates/ferric-rpa/src/dispersion/mbd.rs (ts_atom_params),
dispersion/mbd_rsscs.rs (ts_params_from_volume_ratios), property_bundle.rs
(ts_volume_ratios), dispersion/mbd_scf.rs (live_free_atom_volume),
ferric-scf/src/properties/hirshfeld_grid.rs (promolecule_denominator),
ferric-scf/src/properties/spherical_atom.rs (SphericalFreeAtom) and
ferric-scf/src/properties/slater_proatom.rs (SlaterProatom::single). Every
check prints "FAIL [<name>]" when it fails, and the script exits nonzero if any
did.

Notation (atomic units). v = int rho l^3, x = v/v_free, alpha = x alpha_free,
C6 = x^2 C6_free, R = x^(1/3) R_free, omega = 4 C6/(3 alpha^2),
w = p/p = 1 for a single atom with proatom density p.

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
  6  isolated-atom (mpmath): for the exact hydrogen density the free volume
     weighted with the coded Slater proatom is 15/2, the value with the SCF
     proatom, so an atom with its free atom's density has ratio 1. A floor in the denominator
     breaks this: with 1e-12 the Slater density falls below it at 6.79 Bohr
     and the ratio is 1.0086. A grid that ends at R loses
     Gamma(6, 2 R)/Gamma(6), 2.0% at 6 Bohr.
  7  spherical-shell (sympy): 1/(2l+1) of a shell in each of its orbitals gives
     the density q/(4 pi) phi^2, without angles, for l = 0..3.
  8  averaged-fock (sympy): with the density matrix 1/(2l+1) P in each m block,
     dE = tr(F dD) = tr(Fbar dP) for any symmetric F, with Fbar the mean of the
     m blocks of F, so the radial orbitals are eigenvectors of Fbar.

Mutations (each turns the named check red):
  - C6 scaled by x instead of x^2                      [frequency-unchanged]
  - the volume weight l^3 as l^2                       [volume-scales-as-cube]
  - the first-order function without its r^2/2 term    [hydrogenic-exponent]
  - a floor of 1e-12 in the weight's denominator       [isolated-atom]
  - a shell held in its m = 0 orbital                  [spherical-shell]
  - the m = 0 block of F in place of the mean          [averaged-fock]

Run: python3 scripts/ts_volume_ratio_sympy.py  (needs sympy, mpmath)
"""

import sys

import mpmath as mp
import sympy as sp

FAILED = []
MOMENT = 3  # v = int rho l^MOMENT
FLOOR = mp.mpf("0")  # added to the denominator of the Hirshfeld weight
R_BS_H = mp.mpf("0.25") / mp.mpf("0.529177210903")  # slater_xi_for_z(1) = 1/R


def share(l, m):
    """Fraction of the electrons of a shell in its orbital m."""
    return sp.Rational(1, 2 * l + 1)


def average(blocks):
    """The radial matrix of a channel from the m blocks of F."""
    return sum(blocks, sp.zeros(*blocks[0].shape)) / len(blocks)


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


def isolated_atom():
    mp.mp.dps = 25
    xi = 1 / R_BS_H

    def volume(p, floor):
        def f(r):
            weight = p(r) / (p(r) + floor)
            return 4 * mp.pi * r**5 * mp.exp(-2 * r) / mp.pi * weight

        return mp.quad(f, [0, 2, 4, 6, 7, 8, 10, 13, 14, 16, 20, 30, 60])

    def scf(r):
        return mp.exp(-2 * r) / mp.pi

    def slater(r):
        return xi**3 / mp.pi * mp.exp(-2 * xi * r)

    v_scf, v_slater = volume(scf, FLOOR), volume(slater, FLOOR)
    eps = mp.mpf("1e-12")
    floored = volume(scf, eps) / volume(slater, eps)
    radius = mp.log(xi**3 / (mp.pi * eps)) / (2 * xi)
    cut = mp.gammainc(6, 12) / mp.gamma(6)
    check(
        "isolated-atom",
        abs(v_slater - mp.mpf("7.5")) < 1e-15 and abs(v_scf / v_slater - 1) < 1e-15,
        f"v {float(v_slater):.12f}, ratio {float(v_scf / v_slater):.12f}; a 1e-12 floor "
        f"gives {float(floored):.6f} (p = floor at {float(radius):.2f} Bohr), a grid that "
        f"ends at 6 Bohr loses {float(cut):.5f}",
    )


def spherical_shell():
    theta, phi = sp.symbols("theta phi", real=True)
    ok = True
    for l in range(4):
        total = sum(
            share(l, m) * sp.Abs(sp.Ynm(l, m, theta, phi).expand(func=True)) ** 2
            for m in range(-l, l + 1)
        )
        for t, p in ((0.3, 0.7), (1.1, 2.0), (2.5, 4.0)):
            value = sp.N(total.subs({theta: t, phi: p}), 20)
            ok = ok and abs(value - sp.N(1 / (4 * sp.pi), 20)) < 1e-12
    check("spherical-shell", ok, "sum_m |Y_lm|^2/(2l+1) = 1/(4 pi), l = 0..3")


def averaged_fock():
    ok = True
    for l in (1, 2):
        nm, n = 2 * l + 1, 2
        size = nm * n
        f = sp.Matrix(size, size, lambda i, j: sp.Symbol(f"f{min(i, j)}_{max(i, j)}"))
        dp = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"p{min(i, j)}_{max(i, j)}"))
        dd = sp.diag(*[dp / nm] * nm)
        blocks = [f[m * n : (m + 1) * n, m * n : (m + 1) * n] for m in range(nm)]
        ok = ok and sp.expand((f * dd).trace() - (average(blocks) * dp).trace()) == 0
    check("averaged-fock", ok, "tr(F dD) = tr(Fbar dP), p and d shells")


if __name__ == "__main__":
    scaling()
    poles()
    hydrogenic()
    isolated_atom()
    spherical_shell()
    averaged_fock()
    if FAILED:
        print(f"\n{len(FAILED)} check(s) failed: {FAILED}")
        sys.exit(1)
    print("\nthe TS volume scaling holds")
