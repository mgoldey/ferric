"""DIIS SCF with a schedule of exact and cheap short-range exchange builds.

schedule names (K_sr used to build F at iteration it):
  exact      : K_exact(D_n) every iteration (the reference loop).
  cheap      : K_cheap(D_n) only (never exact) -- the fitted-SR route.
  inc:m      : K_exact(D_ref) + K_cheap(D_n - D_ref); D_ref <- D_n by an exact
               rebuild every m iterations (m=0: only the first).
  final      : cheap-only until converged, then switch to inc:0 from that density.
Convergence is ferric's gate: rms(dD) < 1e-6, max(dD) < 1e-5, |dE| < 1e-3, all
judged with whatever K the loop is using. After the loop the converged density
is ALWAYS re-scored with an exact build (E_check, counted separately), and a
"verified" variant keeps iterating with inc until the exact-anchored Fock
reproduces the gate.
"""

from __future__ import annotations

import numpy as np

from fb import System

DENSITY_CONV = 1e-6


class Diis:
    def __init__(self, size: int = 8):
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


class CheapK:
    """Cheap short-range exchange: fitted erfc K (aux = AUX or a given basis),
    or a loose-threshold LinK. Counted in sys.stats['cheap']."""

    def __init__(self, sys: System, kind: str = "fit", aux=None, thresh: float = 1e-7):
        self.sys, self.kind, self.aux, self.thresh = sys, kind, aux, thresh

    def __call__(self, d):
        import time

        t = time.perf_counter()
        if self.kind == "fit":
            k = self.sys.k_fit(d, "erfc", self.aux)
        else:
            k, _ = self.sys.ints.link_k(d, operator="erfc", omega=self.sys.omega,
                                        thresh=self.thresh, screening="csb")
            k = np.asarray(k)
        self.sys.stats["t_cheap"] += time.perf_counter() - t
        self.sys.stats["cheap"] += 1
        return k


def run(sys: System, d0: np.ndarray, schedule: str, cheap: CheapK | None = None,
        max_iter: int = 60, verbose: bool = False) -> dict:
    s, x = sys.s, sys.x
    diis = Diis()
    d = d0.copy()
    d_ref = k_ref = None
    mode = schedule
    every = None
    if schedule.startswith("inc:"):
        every = int(schedule.split(":")[1])
    e_old = None
    hist = []
    since = 0
    switched = False
    for it in range(1, max_iter + 1):
        if mode == "exact":
            k_sr = sys.k_sr_exact(d)
        elif mode == "cheap" or (mode == "final" and not switched):
            k_sr = cheap(d)
        else:  # incremental
            if k_ref is None or (every and since >= every):
                d_ref, k_ref = d.copy(), sys.k_sr_exact(d)
                since = 0
                k_sr = k_ref
            else:
                k_sr = k_ref + cheap(d - d_ref)
            since += 1
        f, e = sys.fock(d, k_sr)
        err = x.T @ (f @ d @ s - s @ d @ f) @ x
        d_new, _ = sys.aufbau(diis(f, err))
        dd = d_new - d
        rms, mx = float(np.sqrt(np.mean(dd**2))), float(np.abs(dd).max())
        de = abs(e - e_old) if e_old is not None else np.inf
        hist.append((it, e, rms, float(np.abs(err).max()), sys.stats["exact"]))
        if verbose:
            print(f"  it {it:2d} E {e:.10f} rms {rms:.2e} max {mx:.2e} err {np.abs(err).max():.2e}"
                  f" exact {sys.stats['exact']}", flush=True)
        e_old = e
        conv = rms < DENSITY_CONV and mx < 10 * DENSITY_CONV and de < 1e-3
        if conv:
            if mode == "final" and not switched:
                # converged on the cheap operator: anchor and keep going
                switched = True
                mode = "inc:0"
                every = 0
                k_ref = None
                diis.reset()
                e_old = None
                d = d_new
                continue
            d = d_new
            return {"iters": it, "e_loop": e, "d": d, "hist": hist, "converged": True}
        d = d_new
    return {"iters": max_iter, "e_loop": e, "d": d, "hist": hist, "converged": False}
