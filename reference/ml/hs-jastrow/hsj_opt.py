"""Optimisation driver for the brute-force Jastrow-Slater gate."""

import time
import numpy as np
from scipy.optimize import minimize
from hsj_core import FCISpace, JS


def hf_orbitals(s):
    return s["W"][
        : s["na"], :
    ].T.copy()  # (n, nocc) local-basis coefficients of HF occ MOs


def init_x(m, s, rng, jscale=0.3, cnoise=0.05, hf_c=True):
    n = m.n
    x = np.zeros(m.size)
    for ci, (kind, r) in enumerate(m.ch):
        a, b = m.slices[ci]
        if r == "full":
            Jr = rng.normal(size=(n, n)) * jscale * 0.3
            Jr = 0.5 * (Jr + Jr.T)
            x[a:b] = Jr[m.iu]
        else:
            x[a : a + n * r] = rng.normal(size=n * r) * jscale
            x[a + n * r : b] = rng.choice([-1.0, 1.0], size=r) * rng.uniform(
                0.3, 1.0, size=r
            )
    if m.phi_opt:
        C = hf_orbitals(s) + cnoise * rng.normal(size=(n, m.nocc))
        x[m.oC : m.oC + m.nC] = C.reshape(-1)
    if m.rotate:
        x[m.oA :] = 0.01 * rng.normal(size=m.nA)
    return x


def optimize(
    s,
    channels,
    phi_opt=True,
    rotate=False,
    nstart=4,
    seed=0,
    maxiter=3000,
    space=None,
    verbose=False,
    gtol=1e-7,
):
    sp = space or FCISpace(s["n"], s["na"], s["nb"])
    m = JS(sp, s["h"], s["eri"], s["ec"], channels, phi_opt, rotate)
    if not phi_opt:
        m.C0 = hf_orbitals(s)
    rng = np.random.default_rng(seed)
    best = None
    for k in range(nstart):
        x0 = init_x(m, s, rng)
        t = time.time()
        res = minimize(
            m.fg,
            x0,
            jac=True,
            method="L-BFGS-B",
            options=dict(
                maxiter=maxiter, maxfun=maxiter * 2, ftol=1e-14, gtol=gtol, maxcor=30
            ),
        )
        if verbose:
            print(
                f"   start {k}: E={res.fun:.8f} it={res.nit} nfev={res.nfev} {time.time() - t:.1f}s"
            )
        if best is None or res.fun < best[0]:
            best = (res.fun, res.x, res.nit, res.nfev)
    return best, m


def pct(E, s):
    return 100.0 * (E - s["E_hf"]) / (s["E_fci"] - s["E_hf"])
