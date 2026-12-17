"""Q1: how many Gaussians represent erf(w r)/r on r in [0, R] to a relative tolerance?

erf(w r)/r = (2/sqrt(pi)) int_0^w exp(-t^2 r^2) dt.  With t = w s and x = w r:
f(x) = erf(x)/x = (2/sqrt(pi)) int_0^1 exp(-s^2 x^2) ds   (times w).
All rules below are rules in s on [0, 1]; a node s_k, weight v_k gives the
kernel term w * v_k * exp(-(w s_k)^2 r^2), i.e. t_k = w s_k.

Rules:
  gl       Gauss-Legendre on [0,1] in s (= GL in t; the t = w s substitution is a rescale)
  gl_sq    s = u^2, GL in u (clusters nodes at s -> 0)
  log_tr   s = exp(u), trapezoid in u on [u0, 0] + a moment tail for s < exp(u0)
  log_gl   s = exp(u), GL in u on [u0, 0] + the same tail
  geo_gl   composite GL on geometric panels [q^j, q^(j-1)], + tail
  opt      nonlinear least-squares exponential sum (positive weights), started from log_gl
Tail: int_0^{s0} exp(-s^2 x^2) ds = s0 - s0^3 x^2/3 + s0^5 x^4/10 - ...  The first term is a
constant kernel (charge x charge), the second |r1-r2|^2 (charge, dipole and <r^2> moments).
"""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf

W = 0.3
C = 2 / np.sqrt(np.pi)


def f_exact(x):
    x = np.asarray(x, float)
    out = np.empty_like(x)
    small = x < 1e-6
    out[small] = C * (1 - x[small] ** 2 / 3)
    out[~small] = erf(x[~small]) / x[~small]
    return out


def eval_rule(nodes, weights, x, tail=(0.0, 0)):
    s0, order = tail
    val = C * (np.exp(-np.outer(x ** 2, nodes ** 2)) @ weights)
    if s0 > 0:
        # moment tail: sum_{n<order} (-1)^n s0^(2n+1) x^(2n) / (n! (2n+1))
        fact = 1.0
        for n in range(order):
            if n:
                fact *= n
            val = val + C * (-1) ** n * s0 ** (2 * n + 1) * x ** (2 * n) / (fact * (2 * n + 1))
    return val


def gl(n):
    u, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (u + 1), 0.5 * w


def gl_sq(n):
    u, w = gl(n)
    return u ** 2, 2 * u * w


def log_gl(n, u0):
    u, w = np.polynomial.legendre.leggauss(n)
    uu = u0 / 2 * (1 - u)  # maps [-1,1] -> [u0, 0]
    ww = -u0 / 2 * w
    s = np.exp(uu)
    return s, s * ww


def log_tr(n, u0):
    if n < 2:
        return None
    uu = np.linspace(u0, 0, n)
    h = uu[1] - uu[0]
    ww = np.full(n, h)
    ww[[0, -1]] *= 0.5
    s = np.exp(uu)
    return s, s * ww


def geo_gl(panels, q, m):
    u, w = np.polynomial.legendre.leggauss(m)
    ns, ws = [], []
    hi = 1.0
    for _ in range(panels):
        lo = hi * q
        ns.append(lo + (hi - lo) * 0.5 * (u + 1))
        ws.append((hi - lo) * 0.5 * w)
        hi = lo
    return np.concatenate(ns), np.concatenate(ws), hi


def rel_err(nodes, weights, x, tail=(0.0, 0)):
    return np.max(np.abs(eval_rule(nodes, weights, x, tail) / f_exact(x) - 1))


def best_tail(nodes, weights, x, s0):
    return min(((s0, o) for o in range(0, 4)), key=lambda t: rel_err(nodes, weights, x, t))


def minimal(tol, maker, x, nmax=200):
    for n in range(1, nmax):
        res = maker(n)
        if res is None:
            continue
        nodes, weights, tail = res
        e = rel_err(nodes, weights, x, tail)
        if e <= tol:
            return n, e, res
    return None, None, None


def opt_fit(n, x, tol, start):
    """Minimax-ish: least squares on log-weighted relative error, then report max rel err."""
    s, v = start
    p0 = np.concatenate([np.log(s), np.log(v)])

    def resid(p):
        ss, vv = np.exp(p[:n]), np.exp(p[n:])
        return eval_rule(ss, vv, x) / f_exact(x) - 1

    best = None
    for pw in (2, 6):  # crude Lawson-like reweighting toward minimax via L_p
        r = least_squares(lambda p: np.abs(resid(p)) ** (pw / 2) * np.sign(resid(p)), p0,
                          method="lm", max_nfev=3000, xtol=1e-15, ftol=1e-15)
        p0 = r.x
        e = np.max(np.abs(resid(p0)))
        if best is None or e < best[0]:
            best = (e, np.exp(p0[:n]), np.exp(p0[n:]))
    return best


def main():
    out = []
    for R in (20.0, 50.0, 100.0, 200.0):
        x = np.concatenate([np.linspace(0, W * R, 6001), np.geomspace(1e-4, W * R, 2000)])
        x.sort()
        for tol in (1e-6, 1e-8, 1e-10):
            row = {"R_bohr": R, "tol": tol}
            n, e, _ = minimal(tol, lambda n: (*gl(n), (0.0, 0)), x)
            row["gl"] = n
            n, e, _ = minimal(tol, lambda n: (*gl_sq(n), (0.0, 0)), x)
            row["gl_sq"] = n
            # log grids: scan u0, the tail takes over below exp(u0)
            for name, mk in (("log_gl", log_gl), ("log_tr", log_tr)):
                best = None
                for u0 in np.linspace(-1.0, -12.0, 23):
                    def maker(n, u0=u0, mk=mk):
                        r = mk(n, u0)
                        if r is None:
                            return None
                        s, v = r
                        return s, v, best_tail(s, v, x, np.exp(u0))
                    nn, e, res = minimal(tol, maker, x, nmax=80)
                    if nn and (best is None or nn < best[0]):
                        best = (nn, u0, res[2])
                row[name] = best[0] if best else None
                row[name + "_u0"] = round(best[1], 2) if best else None
                row[name + "_tail_order"] = best[2][1] if best else None
            best = None
            for q in (0.5, 0.35, 0.25, 0.15, 0.1):
                for m in range(1, 9):
                    for panels in range(1, 25):
                        s, v, s0 = geo_gl(panels, q, m)
                        tl = best_tail(s, v, x, s0)
                        if rel_err(s, v, x, tl) <= tol:
                            if best is None or panels * m < best[0]:
                                best = (panels * m, q, m, panels, tl[1])
                            break
            row["geo_gl"] = best[0] if best else None
            row["geo_gl_cfg"] = best[1:] if best else None
            # optimized exponential sum, no tail
            nopt = None
            for n in range(4, 30):
                st = log_gl(n, -np.log(W * R) - 1.0)
                e, s, v = opt_fit(n, x, tol, st)
                if e <= tol:
                    nopt = n
                    row["opt_nodes_t"] = (W * s).tolist()
                    row["opt_weights"] = (W * v * C).tolist()
                    break
            row["opt"] = nopt
            print(json.dumps({k: v for k, v in row.items() if not k.startswith("opt_")}),
                  flush=True)
            out.append(row)
    with open(sys.argv[1] if len(sys.argv) > 1 else "results_quad.jsonl", "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
