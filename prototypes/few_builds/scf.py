"""DIIS SCF with a schedule of exact and cheap short-range exchange builds.

K_sr used to build F at density D:
  no anchor yet : K_cheap(D)                                  (pure cheap)
  anchor (Dr,Kr): Kr + K_cheap(D - Dr),  Kr = K_exact(Dr)      (incremental / dual level)
K_cheap is linear in D, so the incremental K's error is the cheap builder's
error on (D - Dr) only, and it vanishes as D -> Dr.

Schedule knobs:
  exact        : K_exact(D) every iteration (the reference loop; no extra check).
  anchor_start : the first build is exact (anchor at the guess); else cheap-only
                 until the cheap SCF converges.
  every        : re-anchor (exact build at the current D) every `every` builds.
Termination: when the loop converges on its approximate operator (ferric's gate:
rms(dD) < 1e-6, max(dD) < 1e-5, |dE| < 1e-3), the candidate density is VERIFIED
by one exact build there: the exact Fock is diagonalized and the gate re-applied.
Pass -> the reported energy is E_exact(candidate). Fail -> that exact build becomes
the new anchor and the SCF continues. So every reported energy is an exact-K
energy of the final density, and every exact build is counted.
"""

from __future__ import annotations

import time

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
    """Cheap short-range exchange of any symmetric D (linear in D).

    kind='fit'  : density-fitted erfc K (System.k_sr_fit: stored DfJk or df_mo route)
    kind='link' : LinK + CSB at a loose threshold.
    kind='cosx' : seminumerical erfc K (AoIntegrals.cosx_k(operator='erfc')) on
                  `grid`, overlap fit `fit`. Linear in D up to its density-driven
                  screen (t = 1e-7 on bound * max|D X|) and the sparse |D| mask.
                  direct=False builds the anchored increment as K(d) - K(d_ref)
                  (K(d_ref) cached per anchor, both at full density, so the
                  screen sees the same density scale); direct=True as K(d - d_ref)."""

    def __init__(self, sys: System, kind: str = "fit", thresh: float = 1e-7,
                 grid=(35, 194, "sgx"), fit: bool = True, direct: bool = False):
        self.sys, self.kind, self.thresh = sys, kind, thresh
        self.grid, self.fit, self.direct = tuple(grid), fit, direct

    def diff(self, d, d_ref):
        """K_cheap(d - d_ref). The fit is exactly linear, so K(d) - K(d_ref) with
        K(d_ref) cached per anchor (rank nocc per call instead of 2 nocc); LinK's
        density-weighted screening is not, so it builds the difference itself."""
        if self.kind == "link" or (self.kind == "cosx" and self.direct):
            return self(d - d_ref)
        if getattr(self, "_ref", None) is not d_ref:
            self._ref, self._kref = d_ref, self(d_ref)
        return self(d) - self._kref

    def __call__(self, d):
        t = time.perf_counter()
        if self.kind == "fit":
            k = self.sys.k_sr_fit(d)
        elif self.kind == "cosx":
            k = np.asarray(self.sys.ints.cosx_k(d, grid=self.grid, overlap_fit=self.fit,
                                                operator="erfc", omega=self.sys.omega))
        else:
            k = np.asarray(self.sys.ints.link_k(d, operator="erfc", omega=self.sys.omega,
                                                thresh=self.thresh, screening="csb")[0])
        self.sys.stats["t_cheap"] += time.perf_counter() - t
        self.sys.stats["cheap"] += 1
        return k


def _gate(dd, de):
    rms, mx = float(np.sqrt(np.mean(dd**2))), float(np.abs(dd).max())
    return rms < DENSITY_CONV and mx < 10 * DENSITY_CONV and de < 1e-3, rms


def run(sys: System, d0: np.ndarray, *, exact: bool = False, cheap: CheapK | None = None,
        anchor_start: bool = False, every: int | None = None, reset_diis: bool = True,
        loose: float | None = None, verify: bool = True,
        max_iter: int = 60, verbose: bool = False) -> dict:
    """loose: run cheap-only until rms(dD) < loose, then anchor (exact build) there.
    verify=False: stop on the incremental operator's own convergence and report its
    energy; the exact check is still computed but NOT counted (diagnostic only)."""
    s, x = sys.s, sys.x
    diis = Diis()
    d = d0.copy()
    d_ref = k_ref = None
    e_old = None
    since = 0
    ex0 = sys.stats["exact"]
    log = []
    rms = np.inf

    def anchor(dd):
        nonlocal d_ref, k_ref, since
        d_ref, k_ref, since = dd.copy(), sys.k_sr_exact(dd), 0
        return k_ref

    for it in range(1, max_iter + 1):
        tag = "C"
        if exact:
            k_sr, tag = sys.k_sr_exact(d), "X"
        elif (k_ref is None and anchor_start and it == 1) or (
            k_ref is not None and every and since >= every
        ) or (k_ref is None and loose and rms < loose):
            k_sr, tag = anchor(d), "A"
        elif k_ref is None:
            k_sr = cheap(d)
        else:
            k_sr = k_ref + cheap.diff(d, d_ref)
        since += 1
        f, e = sys.fock(d, k_sr)
        err = x.T @ (f @ d @ s - s @ d @ f) @ x
        d_new, _ = sys.aufbau(diis(f, err))
        de = abs(e - e_old) if e_old is not None else np.inf
        ok, rms = _gate(d_new - d, de)
        log.append(tag)
        if verbose:
            print(f"  it {it:2d} {tag} E {e:.10f} rms {rms:.2e} err {np.abs(err).max():.2e}",
                  flush=True)
        e_old = e
        d = d_new
        if not ok:
            continue
        if exact:
            return _done(sys, it, e, d, ex0, log, verified=True)
        if not verify:
            st = dict(sys.stats)
            kx = sys.k_sr_exact(d)
            fx, ex = sys.fock(d, kx)
            sys.stats.update({k: st[k] for k in ("exact", "t_exact", "quartets")})
            ok_x, rms_x = _gate(sys.aufbau(fx)[0] - d, 0.0)
            r = _done(sys, it, e, d, ex0, log, verified=False)
            r.update(e_exact_diag=ex, gate_diag=ok_x, rms_diag=rms_x)
            return r
        # verify the candidate with one exact build
        kx = sys.k_sr_exact(d)
        fx, ex = sys.fock(d, kx)
        dx, _ = sys.aufbau(fx)
        ok_x, rms_x = _gate(dx - d, 0.0)
        log.append("V" if ok_x else "v")
        if verbose:
            print(f"  verify E {ex:.10f} exact-gate rms {rms_x:.2e} {'PASS' if ok_x else 'fail'}",
                  flush=True)
        if ok_x:
            return _done(sys, it, ex, d, ex0, log, verified=True)
        d_ref, k_ref, since = d.copy(), kx, 0  # the check becomes the anchor
        if reset_diis:
            diis.reset()
        e_old = None
    return _done(sys, max_iter, e, d, ex0, log, verified=False)


def _done(sys, it, e, d, ex0, log, verified):
    return {"iters": it, "energy": e, "d": d, "exact": sys.stats["exact"] - ex0,
            "verified": verified, "log": "".join(log), "fock": len(log)}
