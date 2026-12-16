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
        self.size, self.fs, self.es, self.ds = size, [], [], []

    def reset(self):
        self.fs, self.es, self.ds = [], [], []

    def shift(self, df, s, x):
        """Re-express the stored history on a new model F_c + df: every stored Fock gets
        the defect added and its commutator error is recomputed at its own density, so
        an anchor (or re-anchor) does not restart DIIS from an empty subspace."""
        self.fs = [f + df for f in self.fs]
        self.es = [x.T @ (f @ d @ s - s @ d @ f) @ x for f, d in zip(self.fs, self.ds)]

    def __call__(self, f, err, d=None):
        self.fs, self.es = (self.fs + [f])[-self.size:], (self.es + [err])[-self.size:]
        self.ds = (self.ds + [d])[-self.size:]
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


class Defect:
    """The model's correction delta(D) ~ F_exact(D) - F_cheap(D) from anchors.

    secant=False: delta(D) = delta(D_k) (the latest anchor; the plain DC model).
    secant=True : multi-secant, delta(D) = delta_k + sum_j a_j (delta_j - delta_k) with
                  a = argmin ||(D - D_k) - sum_j a_j (D_j - D_k)||, i.e. the defect's
                  response is learned along every direction an exact build has seen."""

    def __init__(self, secant=False, keep=6):
        self.secant, self.keep = secant, keep
        self.ds, self.dfs, self.des = [], [], []

    def add(self, d, df, de):
        self.ds, self.dfs, self.des = ((self.ds + [d])[-self.keep:], (self.dfs + [df])[-self.keep:],
                                       (self.des + [de])[-self.keep:])

    def __call__(self, d):
        dk, fk, ek = self.ds[-1], self.dfs[-1], self.des[-1]
        if not self.secant or len(self.ds) < 2:
            return fk, ek
        a_mat = np.stack([(dj - dk).ravel() for dj in self.ds[:-1]], axis=1)
        a, *_ = np.linalg.lstsq(a_mat, (d - dk).ravel(), rcond=1e-10)
        f = fk + sum(aj * (fj - fk) for aj, fj in zip(a, self.dfs[:-1]))
        e = ek + sum(aj * (ej - ek) for aj, ej in zip(a, self.des[:-1]))
        return f, e


def run(sys, d0, *, mode="exact", level="nok", anchor_rms=1e-4, conv=GATE, max_iter=60,
        verbose=False, tight=None, secant=False, keep_diis=False, shift=False, sr_delta=None):
    """mode 'exact' | 'dc'. tight: for mode exact, keep going to rms < tight and report
    the iteration where `conv` first passed (the reference run)."""
    x, s = sys.x, sys.s
    diis = Diis()
    d = d0.copy()
    e_old = None
    rms = np.inf
    ex0, ch0 = sys.n["exact"], sys.n["cheap"]
    t0 = dict(sys.t)
    anchor = None  # Defect once the first exact build is made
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
        elif anchor is None and anchor_rms != np.inf and rms >= anchor_rms:
            f, e = sys.fock_cheap(d, level)
            tag = "c"
        elif anchor is None:
            fx, ex = sys.fock_exact(d)
            fc, ec = sys.fock_cheap(d, level)
            anchor = Defect(secant)
            anchor.add(d.copy(), fx - fc, ex - ec)
            if shift:
                diis.shift(fx - fc, s, x)
            else:
                diis.reset()
            f, e, tag = fx, ex, "A"
        else:
            fc, ec = sys.fock_cheap(d, level)
            df, dE = anchor(d)
            f, e, tag = fc + df, ec + dE, "m"
            if sr_delta:  # SR exchange response by LinK on D - D_a (relative threshold)
                f = f - 0.5 * sys.c_sr * sys.k_sr_delta(d - anchor.ds[-1], sr_delta)
        err = x.T @ (f @ d @ s - s @ d @ f) @ x
        d_new, _ = sys.aufbau(diis(f, err, d))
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
            if tight is not None and rms < tight:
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
        old = anchor(d)[0]
        anchor.add(d.copy(), fx - fc, ex - ec)
        if shift:
            diis.shift(anchor(d)[0] - old, s, x)
        elif not keep_diis:
            diis.reset()
        e_old = None
    return out(max_iter, e, d, False)
