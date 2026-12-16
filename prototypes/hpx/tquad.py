"""Idea #2 stage 0: error of the t-quadrature of the erf kernel alone, with no grid.

    erf(ωr)/r = (2/√π) ∫_0^ω e^{-t²r²} dt  ≈  (2/√π) Σ_m w_m e^{-t_m² r²}  (Gauss–Legendre on [0, ω])

ferric exposes no Gaussian-kernel ERIs (jk takes coulomb/erf/erfc only), but the Gaussian
kernel is the ω-derivative of the erf kernel: d/dω [erf(ωr)/r] = (2/√π) e^{-ω²r²}. So with
E(t) = E_K[erf(t·)] the M-node estimate is exactly

    E_M = Σ_m w_m E'(t_m),   E_exact = E(ω) = ∫_0^ω E'(t) dt.

E(t) is computed by ferric jk (erf, Schwarz 1e-13) at N Chebyshev points of [0, ω] and
differentiated as a Chebyshev series (E is entire and odd in t, so the series converges
geometrically); N ∈ {20, 28} checks the derivative, and one 5-point finite difference
checks it independently. The error E_M - E(ω) is then the t-quadrature error alone.

    tquad.py NAME [NAME...]   -> results_tquad.jsonl
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as C

import ferric
import systems

OMEGA = 0.3
HERE = Path(__file__).parent


def energy_fn(name):
    mol = systems.molecule(name)
    ints = ferric.AoIntegrals(mol, systems.basis())
    D = systems.density(name)
    cache = {}

    def E(t):
        t = float(t)
        if t not in cache:
            _, K = ints.jk(D, "erf", t, 1e-13)
            cache[t] = -0.25 * float(np.sum(D * np.asarray(K)))
        return cache[t]
    return E


def cheb_derivative(E, n):
    # Chebyshev–Lobatto points on [0, ω] (t = 0 gives E = 0 exactly; ferric refuses ω = 0)
    x = np.cos(np.pi * np.arange(n) / (n - 1))
    t = 0.5 * OMEGA * (x + 1)
    vals = np.array([0.0 if ti == 0 else E(ti) for ti in t])
    coef = C.chebfit(x, vals, n - 1)
    dcoef = C.chebder(coef) * (2 / OMEGA)
    return lambda tt: C.chebval(2 * np.asarray(tt) / OMEGA - 1, dcoef)


def main():
    out = open(HERE / "results_tquad.jsonl", "a")
    for name in sys.argv[1:]:
        t0 = time.perf_counter()
        E = energy_fn(name)
        Eex = E(OMEGA)
        d20 = cheb_derivative(E, 20)
        d28 = cheb_derivative(E, 28)
        # finite-difference check of E' at one interior point
        tc, h = 0.2, 2e-3
        fd = (-E(tc + 2 * h) + 8 * E(tc + h) - 8 * E(tc - h) + E(tc - 2 * h)) / (12 * h)
        chk = dict(name=name, kind="check", E_exact=Eex, dE_cheb20_vs_28_max=float(np.max(np.abs(
            d20(np.linspace(0, OMEGA, 200)) - d28(np.linspace(0, OMEGA, 200))))),
            dprime_fd=fd, dprime_cheb28=float(d28(tc)),
            int_of_cheb_derivative_minus_E=float(
                np.sum(np.polynomial.legendre.leggauss(40)[1] * d28(
                    0.5 * OMEGA * (np.polynomial.legendre.leggauss(40)[0] + 1))) * 0.5 * OMEGA - Eex))
        print(json.dumps(chk), flush=True)
        out.write(json.dumps(chk) + "\n")
        for M in (4, 5, 6, 7, 8, 10, 12, 16):
            x, w = np.polynomial.legendre.leggauss(M)
            t = 0.5 * OMEGA * (x + 1)
            w = 0.5 * OMEGA * w
            row = dict(name=name, kind="gl", M=M)
            for lab, d in (("cheb20", d20), ("cheb28", d28)):
                row[f"dE_uEh_{lab}"] = 1e6 * (float(np.sum(w * d(t))) - Eex)
            row["nodes"] = [float(v) for v in t]
            print(json.dumps(row), flush=True)
            out.write(json.dumps(row) + "\n")
        print(name, f"{time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
