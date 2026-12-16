"""DIIS SCF: all-exact, or anchored defect correction (DC) with a cheap full Fock model.

DC: converge on F_cheap until rms(dD) < anchor_rms; anchor there with ONE exact build
(and one cheap build at the same D): model F_m(D) = F_cheap(D) + [F_exact(D_a) - F_cheap(D_a)].
Converge the model to ferric's gate, then VERIFY with one exact build at the candidate:
diagonalize F_exact, re-apply the gate (rms(dD) < 1e-6, max < 1e-5). Pass -> done, the
energy is E_exact(candidate). Fail -> that exact build is the new anchor (+1 cheap build).
Every exact build, the verification included, is counted.
"""
from __future__ import annotations

import time

import numpy as np

GATE = 1e-6


class Diis:
    def __init__(self, size=8):
        self.size, self.fs, self.es = size, [], []

    def reset(self):
        self.fs, self.es = [], []

    def __call__(self, f, err):
        self.fs, self.es = (self.fs + [f])[-self.size:], (self.es + [err])[-self.size:]
        n = len(self.fs)
        b = -np.ones((n + 1, n + 1))
        b[n, n] = 0.0
        b[:n, :n] = [[np.sum(a * c) for c in self.es] for a in self.es]
        rhs = np.zeros(n + 1)
        rhs[n] = -1.0
        try:
            coef = np.linalg.solve(b, rhs)[:n]
        except np.linalg.LinAlgError:
            coef = np.zeros(n)
            coef[-1] = 1.0
        return sum(w * fi for w, fi in zip(coef, self.fs))


def gate(dd, de, conv=GATE):
    rms, mx = float(np.sqrt(np.mean(dd ** 2))), float(np.abs(dd).max())
    return rms < conv and mx < 10 * conv and de < 1e-3, rms, mx


def run(sys, d0, *, mode="exact", level="nok", anchor_rms=1e-4, conv=GATE, max_iter=60,
        verbose=False, tight=None):
    """mode 'exact' | 'dc'. tight: for mode exact, keep going to rms < tight and report
    the iteration where `conv` first passed (the reference run)."""
    x, s = sys.x, sys.s
    diis = Diis()
    d = d0.copy()
    e_old = None
    rms = np.inf
    ex0, ch0 = sys.n["exact"], sys.n["cheap"]
    t0 = dict(sys.t)
    anchor = None  # (dF, dE)
    log, first_pass = [], None
    t_start = time.perf_counter()

    def out(it, e, d, verified):
        dt = {k: sys.t.get(k, 0.0) - t0.get(k, 0.0) for k in sys.t}
        return dict(iters=it, energy=e, d=d, exact=sys.n["exact"] - ex0,
                    cheap=sys.n["cheap"] - ch0, log="".join(log), verified=verified,
                    first_pass=first_pass, times=dt, wall=time.perf_counter() - t_start)

    for it in range(1, max_iter + 1):
        if mode == "exact":
            f, e = sys.fock_exact(d)
            tag = "X"
        elif anchor is None and rms >= anchor_rms:
            f, e = sys.fock_cheap(d, level)
            tag = "c"
        elif anchor is None:
            fx, ex = sys.fock_exact(d)
            fc, ec = sys.fock_cheap(d, level)
            anchor = (fx - fc, ex - ec)
            diis.reset()
            f, e, tag = fx, ex, "A"
        else:
            fc, ec = sys.fock_cheap(d, level)
            f, e, tag = fc + anchor[0], ec + anchor[1], "m"
        err = x.T @ (f @ d @ s - s @ d @ f) @ x
        d_new, _ = sys.aufbau(diis(f, err))
        de = abs(e - e_old) if e_old is not None else np.inf
        ok, rms, mx = gate(d_new - d, de, conv)
        log.append(tag)
        if verbose:
            print(f"  it {it:2d} {tag} E {e:.10f} rms {rms:.2e} max {mx:.1e}", flush=True)
        e_old, d = e, d_new
        if mode == "exact":
            if ok and first_pass is None:
                first_pass = it
            if tight is None and ok:
                return out(it, e, d, True)
            if tight is not None and gate(d_new - d, 0.0, tight)[0] is not None and rms < tight:
                return out(it, e, d, True)
            continue
        if not ok or anchor is None:
            if ok and anchor is None:  # cheap SCF converged before the anchor rule fired
                rms = 0.0
            continue
        # verify the candidate with one exact build
        fx, ex = sys.fock_exact(d)
        dx, _ = sys.aufbau(fx)
        okx, rx, mxx = gate(dx - d, 0.0, conv)
        log.append("V" if okx else "v")
        if verbose:
            print(f"  verify E {ex:.10f} rms {rx:.2e} max {mxx:.1e} {'PASS' if okx else 'fail'}",
                  flush=True)
        if okx:
            return out(it, ex, d, True)
        fc, ec = sys.fock_cheap(d, level)
        anchor = (fx - fc, ex - ec)
        diis.reset()
        e_old = None
    return out(max_iter, e, d, False)
