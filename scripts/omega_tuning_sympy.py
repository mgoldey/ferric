#!/usr/bin/env python3
"""Sympy/numpy checks of the omega tuning of range-separated hybrids.

Theory: `book/src/09-kohn-sham/04-hybrids.md#hybrids-tuning`.
Code: crates/ferric-scf/src/omega_tuning.rs (eval_j_seeded, tune_omega,
OmegaTuneConfig::default). Every check prints "FAIL [<name>]" when it fails, and
the script exits nonzero if any did.

Notation (atomic units). J = eps_H(N) + E(N-1) - E(N); E(N-1+n) the ground-state
energy with n electrons in the HOMO; [a, b] the search bracket, c and d its
interior points, q = INVPHI.

  1  orbital-energy-is-slope (sympy): for the energy of n_i-weighted orthonormal
     orbitals with a two-electron part symmetric under exchange of the two
     electrons, dE/dn_k = eps_k at fixed orbitals.
  2  curvature (sympy): J = int_0^1 [E'(1) - E'(n)] dn, so J = 0 for an E linear
     in n and J = C/2 for one of constant curvature C.
  3  koopmans-frozen (sympy): for Hartree-Fock with frozen orbitals
     E(N-1) - E(N) = -eps_k, so J is the relaxation energy of the cation, <= 0.
  4  golden-ratio (sympy): q^2 = 1 - q makes the retained interior point the new
     one in both branches; the bracket shrinks by q per step.
  5  search-steps (numpy): the transcribed loop with the default settings makes
     11 steps and 13 evaluations, and each evaluated omega of water with
     wB97X-V (the table in the book) comes out in order.
  6  best-in-bracket (numpy): for 400 random unimodal |J| the point returned is
     within the final bracket of the minimum, so its error is below omega_tol.
  7  no-root (numpy): if J has no root in the bracket the search ends at the
     edge nearest the root with a bracket below omega_tol; J then has one sign
     at every evaluation, and converged is false. Over the 400 functions of
     check 6 with a root farther than omega_tol from both edges J always
     changes sign.
  8  cap-flag (numpy): a cap equal to the evaluations needed (13) meets the
     tolerance and is converged; one less is not.

Mutations (each turns the named check red):
  - J with the sign of eps_H flipped                  [curvature]
  - INVPHI as 0.6                                     [search-steps]
  - converged without the sign change of J            [no-root]
  - the width tested before a step only               [cap-flag]
  - the branches of the comparison swapped            [best-in-bracket]
  - the exchange part of the two-electron term dropped [koopmans-frozen]

Run: python3 scripts/omega_tuning_sympy.py  (needs sympy, numpy)
"""

import sys

import numpy as np
import sympy as sp

FAILED = []
rng = np.random.default_rng(7)
INVPHI = 0.6180339887498949  # tune_omega


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILED.append(name)


def j_value(eps_homo, e_neutral, e_cation):
    """OmegaEval::j."""
    return eps_homo + e_cation - e_neutral


def slopes():
    m = 4
    n = sp.symbols(f"n0:{m}")
    h = sp.symbols(f"h0:{m}")
    g = sp.Matrix(m, m, lambda i, j: sp.Symbol(f"g{min(i, j)}{max(i, j)}"))
    energy = sum(n[i] * h[i] for i in range(m)) + sum(
        n[i] * n[j] * g[i, j] for i in range(m) for j in range(m)
    ) / sp.Integer(2)
    eps = [h[k] + sum(n[j] * g[k, j] for j in range(m)) for k in range(m)]
    ok = all(sp.expand(sp.diff(energy, n[k]) - eps[k]) == 0 for k in range(m))
    check("orbital-energy-is-slope", ok)

    x = sp.Symbol("x")
    c = sp.symbols("c0:5")
    e = sum(c[k] * x**k for k in range(5))  # a general quartic
    de = sp.diff(e, x)
    j = j_value(de.subs(x, 1), e.subs(x, 1), e.subs(x, 0))
    average = sp.integrate(de.subs(x, 1) - de, (x, 0, 1))
    quadratic = j.subs({c[3]: 0, c[4]: 0})
    check(
        "curvature",
        sp.expand(j - average) == 0 and sp.expand(quadratic - c[2]) == 0,
        "J = C/2 with C = 2 c2",
    )


def koopmans():
    n = 4
    h = sp.symbols(f"h0:{n}")
    coul = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"J{min(i, j)}{max(i, j)}"))
    exch = sp.Matrix(
        n,
        n,
        lambda i, j: coul[i, i] if i == j else sp.Symbol(f"K{min(i, j)}{max(i, j)}"),
    )

    def anti(i, j):
        return coul[i, j] - exch[i, j]

    def energy(occ):
        return sum(h[i] for i in occ) + sum(anti(i, j) for i in occ for j in occ) / 2

    k = n - 1
    eps = h[k] + sum(coul[k, j] - exch[k, j] for j in range(n))
    j = j_value(eps, energy(range(n)), energy(range(k)))
    check("koopmans-frozen", sp.expand(j) == 0)


def golden():
    q = (sp.sqrt(5) - 1) / 2
    a, b = sp.symbols("a b")
    c, d = b - (b - a) * q, a + (b - a) * q
    left = d - (d - a) * q, a + (d - a) * q  # b <- d
    right = b - (b - c) * q, c + (b - c) * q  # a <- c
    ok = sp.simplify(left[1] - c) == 0 and sp.simplify(right[0] - d) == 0
    ok = ok and sp.simplify((d - a) / (b - a) - q) == 0
    ok = ok and sp.simplify((b - c) / (b - a) - q) == 0
    check("golden-ratio", ok and abs(float(q) - INVPHI) < 2e-16)


def tune(jfun, lo=0.1, hi=1.0, tol=5e-3, max_evals=24):
    """tune_omega without the SCF, branch and stability work."""
    evals = []

    def f(w):
        evals.append((w, jfun(w)))
        return abs(evals[-1][1])

    a, b = lo, hi
    c = b - (b - a) * INVPHI
    d = a + (b - a) * INVPHI
    fc, fd = f(c), f(d)
    while (b - a) >= tol and len(evals) < max_evals:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - (b - a) * INVPHI
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + (b - a) * INVPHI
            fd = f(d)
    best = min(evals, key=lambda e: abs(e[1]))
    signs = {np.sign(j) for _, j in evals}
    changes = signs not in ({1.0}, {-1.0})
    converged = (b - a) < tol and changes
    return best, evals, converged, (a, b)


# The water table of the book: omega and J, sorted by omega.
WATER = np.array(
    [
        (0.31246, 4.869e-02),
        (0.44377, 1.326e-02),
        (0.47477, 6.306e-03),
        (0.49392, 2.251e-03),
        (0.50124, 7.484e-04),
        (0.50404, 1.813e-04),
        (0.50576, -1.673e-04),
        (0.50683, -3.821e-04),
        (0.50856, -7.285e-04),
        (0.51308, -1.629e-03),
        (0.52492, -3.942e-03),
        (0.57508, -1.306e-02),
        (0.65623, -2.573e-02),
    ]
)


def search():
    best, evals, converged, (a, b) = tune(lambda w: np.interp(w, *WATER.T))
    seen = np.sort([w for w, _ in evals])
    same = len(seen) == 13 and np.max(np.abs(seen - WATER[:, 0])) < 6e-6
    check(
        "search-steps",
        same and converged and abs(best[0] - 0.5057647468726341) < 1e-12,
        f"{len(seen)} evaluations, bracket {b - a:.3e}, omega* {best[0]:.13f}",
    )

    worst = 0.0
    for _ in range(400):
        root, slope, bend = rng.uniform(0.12, 0.98), *rng.uniform(0.05, 0.4, 2)
        best, _, conv, _ = tune(
            lambda w, r=root, s=slope, q=bend: s * (r - w) + q * (r - w) ** 3
        )
        worst = max(worst, abs(best[0] - root) if conv else 1.0)
    check("best-in-bracket", worst < 5e-3, f"largest error {worst:.2e}")

    best, _, converged, (a, b) = tune(lambda w: 0.3 * (1.5 - w))
    check(
        "no-root",
        not converged and b - a < 5e-3 and best[0] > 0.99 and abs(best[1]) > 0.1,
        f"omega* {best[0]:.4f}, J {best[1]:.3f}, converged {converged}",
    )
    caps = {cap: tune(lambda w: 0.5 - w, max_evals=cap)[2] for cap in (12, 13)}
    check("cap-flag", caps == {12: False, 13: True}, f"converged by cap {caps}")


if __name__ == "__main__":
    slopes()
    koopmans()
    golden()
    search()
    if FAILED:
        print(f"\n{len(FAILED)} check(s) failed: {FAILED}")
        sys.exit(1)
    print("\nthe tuning condition and the search hold")
