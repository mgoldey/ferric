#!/usr/bin/env python3
"""Local (amplitude-threshold) closed-shell CCSD and linearized CCSD: prototype.

Equations: book/src/16-coupled-cluster/14-local-ccsd.md. The residuals are the
functions of scripts/cc_local_ccsd_sympy.py, which the proof checks; integrals,
localization and the pair domains are those of scripts/local_ccd_proto.py.
Amplitudes are dense and masked, so this measures errors and counts, not speed.

Doubles: the mask on max(|(ia|jb)|, |(ib|ja)|) of local CCD, sharp (--ratio 1)
or with the smooth window eps/ratio..eps. Its level shift is the one of
book/src/13-local-mp2/07-smooth-cutoff.md; the Fock-propagated screen, the
occupied gate and the near-level averages are left out. Intermediates live on
the pair domains, whose weights are the union of their elements' weights; in
LCCSD the integrals that multiply the singles do too.

Singles (--singles):
  all      every t_i^a;
  domain   the virtuals of the domain of the diagonal pair (i, i);
  <float>  |t_i^a| > this value, with t_i^a estimated as R1[T2]/(f_ii - f_aa)
           from the masked first-order doubles.

    python scripts/local_ccsd_proto.py testdata/molecules/water.xyz cc-pvdz \
        --eps 0 1e-4 --method ccsd lccsd
"""

import argparse
import json
import pathlib
import sys
import tempfile
import time

import numpy as np

from cc_local_ccsd_sympy import linear_residuals, residuals
from local_ccd_proto import System

METHODS = ("ccsd", "lccsd")
ROOT = pathlib.Path(__file__).resolve().parents[1]


def factors(s):
    return s.foo, s.fvv, s.boo, s.bov, s.bvv


def power(ratio):
    """The exponent of the mean: 8, and larger for a window narrower than a
    factor of 2 (`ferric-mp2/src/cutoff.rs`)."""
    return 8.0 * max(1.0, np.log(2) / np.log(ratio))


def window(x, eps, ratio):
    """The weight of book section lmp2-smooth-cutoff: 1 at |x| >= eps, 0 at
    |x| <= eps/ratio; the sharp test at ratio 1."""
    if eps == 0.0:
        return np.ones_like(x)
    if ratio == 1.0:
        return (x > eps).astype(float)
    with np.errstate(divide="ignore"):
        u = np.log(ratio * x / eps) / (np.log(ratio) - np.log(2) / power(ratio))
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10 - 15 * u + 6 * u * u)


def larger(x, y, ratio):
    """max(x, y), or its smooth stand-in (the power mean), of x, y >= 0."""
    hi = np.maximum(x, y)
    if ratio == 1.0:
        return hi
    # scaled by the larger, so that a high power does not underflow
    p = power(ratio)
    part = np.divide(np.minimum(x, y), hi, out=np.zeros_like(hi), where=hi > 0)
    return hi * (0.5 * (1 + part**p)) ** (1 / p)


class Weights:
    """Weights of the doubles (compound matrix), of the intermediates' pair
    domains, and of the singles."""

    def __init__(self, s, eps, ratio=1.0, singles="all"):
        no, nv = s.no, s.nv
        self.w2 = window(larger(np.abs(s.V), np.abs(s.Vx), ratio), eps, ratio)
        w4 = self.w2.reshape(no, nv, no, nv)
        # 1 - prod_b (1 - w): 1 if any partner is whole, 0 if all are gone, and
        # without the kink of max_b w where two partners have equal weights
        gone = (1 - w4) * (1 - w4.transpose(0, 3, 2, 1))
        dom = (1 - gone.prod(axis=3)).transpose(0, 2, 1)  # [i, j, a]
        inter = dom[:, :, :, None] * dom[:, :, None, :]  # [i, j, a, b]
        self.inter = inter.transpose(0, 2, 1, 3).reshape(no * nv, no * nv)
        self.domains = dom
        if eps == 0.0:
            self.inter = self.domains = None
        if singles == "all":
            self.w1 = np.ones((no, nv))
        elif singles == "domain":
            self.w1 = dom[np.arange(no), np.arange(no)]
        else:
            self.w1 = window(np.abs(first_singles(s, self)), float(singles), ratio)

    def cut(self, x):
        return x if self.inter is None else x * self.inter


def local_gaps(s):
    return np.diag(s.fvv)[None, :] - np.diag(s.foo)[:, None]


def first_singles(s, weights):
    """The singles that the masked first-order doubles drive."""
    gap = local_gaps(s).ravel()
    t = -weights.w2 * s.V / (gap[:, None] + gap[None, :])
    r1 = linear_residuals(factors(s), np.zeros((s.no, s.nv)), t, weights.cut)[0]
    return -r1 / local_gaps(s)


class Preconditioner:
    """W K W + (1 - W^2)/D on the unweighted residual's side: K is the inverse
    Fock operator, D its local diagonal."""

    def __init__(self, s, w):
        self.w, self.s = w, s
        self.u = np.kron(s.uo, s.uv)
        self.e = (s.ev[None, :] - s.eo[:, None]).ravel()
        gap = local_gaps(s)
        self.d1, d = gap, gap.ravel()
        self.d2 = d[:, None] + d[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            self.shift1 = np.where(w.w1 > 0, self.d1 * (1 / w.w1**2 - 1), 0.0)
            self.shift2 = np.where(w.w2 > 0, self.d2 * (1 / w.w2**2 - 1), 0.0)

    def __call__(self, r1, r2):
        w1, w2, u, e = self.w.w1, self.w.w2, self.u, self.e
        x1, x2 = w1 * r1, w2 * r2
        y1 = (u @ ((u.T @ (w1 * x1).ravel()) / e)).reshape(x1.shape)
        y2 = u @ ((u.T @ (w2 * x2) @ u) / (e[:, None] + e[None, :])) @ u.T
        return (
            w1 * (w1 * y1 + (1 - w1**2) * x1 / self.d1),
            w2 * (w2 * y2 + (1 - w2**2) * x2 / self.d2),
        )


def solve(s, eps, method, ratio=1.0, singles="all", tol=1e-9, max_iter=120, diis=8):
    """Energy and counts of `method`. tol bounds the largest residual."""
    w = Weights(s, eps, ratio, singles)
    pre = Preconditioner(s, w)
    equations = {"ccsd": residuals, "lccsd": linear_residuals}[method]
    kept = {"domains": w.domains} if method == "lccsd" else {}
    on1, on2 = w.w1 > 0, w.w2 > 0
    t1 = np.zeros((s.no, s.nv))
    t2 = -pre(t1, s.V)[1]
    hist = []
    for it in range(max_iter):
        r1, r2, e = equations(factors(s), t1, t2, w.cut, **kept)
        r1 = np.where(on1, r1 + pre.shift1 * t1, 0.0)
        r2 = np.where(on2, r2 + pre.shift2 * t2, 0.0)
        # the residual of t = W y, whose shift stays bounded
        size = max(np.abs(w.w1 * r1).max(), np.abs(w.w2 * r2).max())
        if size < tol:
            break
        d1, d2 = pre(r1, r2)
        hist.append((t1 - d1, t2 - d2, d1, d2))
        hist = hist[-diis:]
        n = len(hist)
        a = -np.ones((n + 1, n + 1))
        a[n, n] = 0.0
        for p in range(n):
            for q in range(p, n):
                dot = np.vdot(hist[p][2], hist[q][2]) + np.vdot(hist[p][3], hist[q][3])
                a[p, q] = a[q, p] = dot
        rhs = np.zeros(n + 1)
        rhs[n] = -1.0
        scale = max(a[n - 1, n - 1], 1e-300)
        a[:n, :n] /= scale
        c = np.linalg.lstsq(a, rhs, rcond=None)[0][:n]
        t1 = sum(ci * h[0] for ci, h in zip(c, hist))
        t2 = sum(ci * h[1] for ci, h in zip(c, hist))
    else:
        raise RuntimeError(f"{method} eps={eps} did not converge: |R| = {size:.1e}")
    return {
        "method": method,
        "eps": eps,
        "ratio": ratio,
        "singles": str(singles),
        "e_corr": float(e),
        "kept": int(on2.sum()),
        "kept_fraction": float(on2.mean()),
        "kept_singles": int(on1.sum()),
        "t1_norm": float(np.linalg.norm(t1)),
        "iterations": it,
    }


def water_dimer(point, step):
    """xyz text of the S22 water dimer with the second molecule moved by
    point * step Angstrom along the O-O line (ferric_testkit::scan)."""
    text = (ROOT / "testdata/molecules/s22/water_dimer.xyz").read_text()
    atoms = [line.split() for line in text.split("\n")[2:] if line.strip()]
    x = np.array([[float(v) for v in a[1:4]] for a in atoms])
    along = x[3] - x[0]
    x[3:] += point * step * along / np.linalg.norm(along)
    rows = [f"{a[0]} {r[0]:.12f} {r[1]:.12f} {r[2]:.12f}" for a, r in zip(atoms, x)]
    return f"{len(rows)}\nwater dimer\n" + "\n".join(rows) + "\n"


def quartic_residual(y):
    x = np.linspace(-1, 1, len(y))
    fit = np.polynomial.polynomial.polyfit(x, y - np.mean(y), 4)
    return np.abs(y - np.mean(y) - np.polynomial.polynomial.polyval(x, fit)).max()


def fourth_difference(y):
    return np.abs(np.diff(y, 4)).max()


def scan(points, step, method, settings, out=None, start=0.0):
    """Energies along the water dimer from `start` (Angstrom), 6-31G; settings:
    (eps, ratio, singles)."""
    # the fourth difference at twice the step needs five points
    if points < 9:
        raise SystemExit("scan: --points must be at least 9")
    curves = [[] for _ in settings]
    for p in range(points):
        with tempfile.NamedTemporaryFile("w", suffix=".xyz") as fh:
            fh.write(water_dimer(start / step + p, step))
            fh.flush()
            s = System(fh.name, "6-31g", "cc-pvdz-ri")
        for curve, (eps, ratio, singles) in zip(curves, settings):
            curve.append(solve(s, eps, method, ratio, singles, tol=1e-10)["e_corr"])
    for (eps, ratio, singles), y in zip(settings, curves):
        row = {
            "scan": "water dimer",
            "method": method,
            "eps": eps,
            "ratio": ratio,
            "singles": singles,
            "points": points,
            "step": step,
            "start": start,
            "quartic_residual": quartic_residual(y),
            "fourth_difference": fourth_difference(y),
            # the same path at twice the step: 16 times larger if smooth
            "fourth_difference_2h": fourth_difference(y[::2]),
            "energies": y,
        }
        print({k: v for k, v in row.items() if k != "energies"}, flush=True)
        if out:
            with open(out, "a") as fh:
                fh.write(json.dumps(row) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("xyz", help="a geometry, or `scan` for the water dimer scan")
    ap.add_argument("basis")
    ap.add_argument("--aux", default=None)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.0])
    ap.add_argument("--method", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--singles", nargs="+", default=["all"])
    ap.add_argument("--ratio", type=float, default=1.0)
    ap.add_argument("--frozen-core", type=int, default=0)
    ap.add_argument("--json", help="append one JSON line per result to this file")
    ap.add_argument("--points", type=int, default=21, help="scan points")
    ap.add_argument("--step", type=float, default=0.002, help="scan step, Angstrom")
    ap.add_argument("--start", type=float, default=0.0, help="scan start, Angstrom")
    args = ap.parse_args(argv)
    if not 1.0 <= args.ratio < float("inf"):
        ap.error(f"--ratio must be a finite number of at least 1, not {args.ratio}")
    if args.xyz == "scan":
        cases = [(e, r, s) for e in args.eps for s in args.singles for r in (1.0, 2.0)]
        for method in args.method:
            settings = [(0.0, 1.0, "all")] + cases
            scan(args.points, args.step, method, settings, args.json, args.start)
        return
    default = {"6-31g": "cc-pvdz-ri"}.get(args.basis.lower(), f"{args.basis}-ri")
    aux = args.aux or default
    s = System(args.xyz, args.basis, aux, args.frozen_core)
    print(f"# {args.xyz} {args.basis}/{aux} no={s.no} nv={s.nv} fc={args.frozen_core}")
    for method in args.method:
        for eps in args.eps:
            for singles in args.singles:
                t0 = time.time()
                res = solve(s, eps, method, args.ratio, singles)
                res.update(
                    xyz=args.xyz,
                    basis=args.basis,
                    aux=aux,
                    no=s.no,
                    nv=s.nv,
                    frozen_core=args.frozen_core,
                    seconds=round(time.time() - t0, 1),
                )
                print(
                    f"{method:6s} eps={eps:7.1e} singles={singles:7s} "
                    f"E={res['e_corr']:.10f} kept={res['kept_fraction']:.4f} "
                    f"t1={res['kept_singles']}/{s.no * s.nv} it={res['iterations']} "
                    f"{res['seconds']}s",
                    flush=True,
                )
                if args.json:
                    with open(args.json, "a") as fh:
                        fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    sys.exit(main())
