"""Fit global weights (and then functional weights) on the train set; evaluate held-out.

Usage: python run_fit.py [--exclude H2O,N2] [--tag name]
Writes results/<tag>.json with every per-point energy error (mEh) and the fitted parameters.
"""

import sys, json, os, argparse, time
import numpy as np
from scipy.optimize import least_squares
import family as F, dataset, lcc

MEH = 1e3
PEN = 40.0  # residual (mEh) charged to a non-converged training solve


def load_points(split, exclude=()):
    return [F.Point(n, f, split) for n, f in dataset.points(split) if n not in exclude]


def residuals_for(points, beta, gamma, s0, side):
    r = []
    for p in points:
        o = p.run(beta, gamma, s0, side)
        r.append((o["e"] - p.fci) * MEH if o["converged"] else PEN)
    return np.array(r)


def fit(
    points,
    x0,
    mode,
    s0=0.1,
    side="both",
    lam=0.0,
    prior=None,
    f_scale=3.0,
    verbose=True,
):
    """mode 'global': x = beta(3); 'func': x = beta(3)+gamma(3)."""

    def unpack(x):
        return x[:3], (x[3:6] if mode == "func" else None)

    def fun(x):
        b, g = unpack(x)
        r = residuals_for(points, b, g, s0, side)
        if lam and mode == "func":
            r = np.concatenate([r, np.sqrt(lam) * x[3:6]])
        return r

    t = time.time()
    sol = least_squares(
        fun, x0, loss="soft_l1", f_scale=f_scale, diff_step=1e-3, max_nfev=60
    )
    if verbose:
        print(
            f"  fit[{mode}] x={np.round(sol.x, 4)} cost={sol.cost:.3f} nfev={sol.nfev} {time.time() - t:.0f}s",
            flush=True,
        )
    return sol.x


def table(points, methods):
    """methods: dict name -> callable(point)->(energy or nan, converged)."""
    rows = []
    for p in points:
        row = dict(name=p.name, f=p.f, group=p.group)
        for m, fn in methods.items():
            e, c = fn(p)
            row[m] = (e - p.fci) * MEH if c else None
        rows.append(row)
    return rows


def summarize(rows, methods, label):
    print(f"--- {label}: MAE (mEh) over converged points, #nonconverged")
    for m in methods:
        v = [abs(r[m]) for r in rows if r[m] is not None]
        nc = sum(r[m] is None for r in rows)
        print(
            f"   {m:14s} MAE {np.mean(v):8.3f}   max {np.max(v):8.3f}   nonconv {nc}/{len(rows)}"
        )


def npe(rows, methods):
    """non-parallelity error: max-min of the error over each molecule's curve (all groups)."""
    out = {}
    for name in sorted({r["name"] for r in rows}):
        pts = [r for r in rows if r["name"] == name]
        if len(pts) < 2:
            continue
        out[name] = {}
        for m in methods:
            v = [r[m] for r in pts if r[m] is not None]
            out[name][m] = (max(v) - min(v)) if len(v) == len(pts) else None
    return out
