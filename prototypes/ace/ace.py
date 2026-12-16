"""ACE (adaptive compression of exchange) as the cheap exchange between exact builds.

Fock (ferric conventions, K positive semidefinite for a PSD density):
    F = h + J(D) - 0.5 (c_sr K_erfc(D) + c_lr K_erf(D)) + V_xc(D)

Compression of an exact AO exchange matrix K (built at D_n) onto occupied
orbitals C (nao x nocc, C^T S C = 1, D_n = 2 C C^T):
    W = K C,  M = C^T W = L L^T (SPD),  xi = W L^{-T},  K_ACE = xi xi^T = W M^-1 W^T
K_ACE C = W exactly, K_ACE symmetric, rank nocc. No S metric appears: the AO
matrix <mu|K|nu> already carries both bra and ket, and W = <mu|K|phi_i>.
(Lin's -xi xi^T has the minus because his operator is the negative exchange;
here the -0.5 c in F carries the sign.) K_ACE <= K (Schur complement), so the
ACE exchange energy is an upper bound away from the compression orbitals.

Other compressions of the same exact K (for comparison):
  frozen : K itself (dense nao^2 matrix; free in a Gaussian basis -- this is
           what ACE's low rank buys nothing over here)
  occri  : occ-RI-K form K C C^T S + S C C^T K - S C M C^T S (exact on the
           occupied columns, zero virtual-virtual block)

Outer/inner SCF (Lin 2016, Alg. 1 adapted to DIIS):
  outer n: exact K_sr (LinK+CSB, counted) [+ fitted K_lr] at D_n -> exact Fock
           F_x(D_n). VERIFY: aufbau(F_x) vs D_n through ferric's gate (rms<1e-6,
           max<1e-5); pass -> converged, E = E_exact(D_n). Else compress at C_n.
  inner  : DIIS step from F_x, then Fock builds with the compressed operator(s)
           frozen (J, V_xc and any non-compressed exchange rebuilt), for a fixed
           count or until the inner SCF passes the gate on its own operator.
Every reported energy is an exact energy of a density that passed the exact gate.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

import ferric
import fb
from fb import System
from scf import Diis, _gate

ROOT = Path("/home/user/ferric")


class Sys(System):
    """fb.System for any xyz file (fb.System only takes alkane_N)."""

    def __init__(self, xyz: str, basis: str = "def2-svp", max_gb: float = 0.3,
                 lr_aux=None, stored: bool | None = None):
        self.n, self.max_gb, self.xyz = None, max_gb, xyz
        self.mol = ferric.Molecule.from_xyz(str(xyz))
        self.bs = ferric.BasisSet.bundled(basis)
        self.aux = ferric.BasisSet.bundled(fb.AUX)
        self.ints = ferric.AoIntegrals(self.mol, self.bs)
        self.nao = self.ints.nao
        self.nocc = self.ints.nelec // 2
        self.s = self.ints.overlap()
        self.h = self.ints.hcore()
        self.enuc = self.ints.nuclear_repulsion()
        w, u = np.linalg.eigh(self.s)
        self.x = u / np.sqrt(w)
        self.xcf = self.ints.xc_functional(fb.XC)
        self.c_sr, self.c_lr, self.omega = self.xcf.exchange_mix
        self.jb = self.ints.split_ri_j(self.aux)
        self.eye = np.eye(self.nao)
        self.lr_aux = lr_aux or self.aux
        self.sr_aux = self.aux
        words = self.ints.n_aux(self.lr_aux) * self.nao**2
        self.stored = stored if stored is not None else words * 8 < 0.8e9
        self._lr = self._sr = None
        if self.stored:
            self._lr = self.ints.df_jk(self.lr_aux, operator="erf", omega=self.omega)
        self.stats = {"exact": 0, "cheap": 0, "t_exact": 0.0, "t_cheap": 0.0,
                      "t_lr": 0.0, "t_j": 0.0, "t_xc": 0.0, "quartets": 0,
                      "lr": 0, "fock": 0, "t_ace": 0.0}

    def k_lr(self, d):
        self.stats["lr"] += 1
        return super().k_lr(d)

    def fock_parts(self, d, k_sr, k_lr=None, k_tot=None):
        """F, E with the given exchange pieces; k_tot (already c-weighted) overrides."""
        self.stats["fock"] += 1
        j = self.j(d)
        exc, vxc = self.vxc(d)
        if k_tot is None:
            if k_lr is None:
                k_lr = self.k_lr(d)
            k_tot = self.c_sr * k_sr + self.c_lr * k_lr
        f = self.h + j - 0.5 * k_tot + vxc
        e = (float(np.sum(d * self.h)) + 0.5 * float(np.sum(d * j))
             - 0.25 * float(np.sum(d * k_tot)) + exc + self.enuc)
        return f, e

    def aufbau_c(self, f):
        e, u = np.linalg.eigh(self.x.T @ f @ self.x)
        c = (self.x @ u)[:, : self.nocc]
        return 2.0 * c @ c.T, c

    def natural_c(self, d):
        """nocc S-orthonormal natural orbitals of a (non-idempotent) guess density."""
        a = self.x.T @ self.s @ d @ self.s @ self.x
        w, u = np.linalg.eigh(0.5 * (a + a.T))
        return (self.x @ u)[:, ::-1][:, : self.nocc]


def compress(k, c, s, mode="ace"):
    if mode == "frozen":
        return k
    w = k @ c
    m = c.T @ w
    m = 0.5 * (m + m.T)
    if mode == "occri":
        sc = s @ c
        return w @ sc.T + sc @ w.T - sc @ m @ sc.T
    if mode == "ace_indef":  # K - K_fit is indefinite: W M^-1 W^T via a solve, no Cholesky
        return w @ np.linalg.solve(m, w.T)
    lo = np.linalg.cholesky(m)
    xi = solve_triangular(lo, w.T, lower=True).T  # W L^{-T}
    return xi @ xi.T


def ace_scf(sys: Sys, d0, *, mode="ace", which="sr", inner=None, inner_tol=None,
            adaptive=None, keep_diis=True, odiis=False, max_outer=40, max_inner=40, verbose=False):
    """which: 'sr' (compress K_sr; K_lr fitted every Fock), 'joint' (one compression
    of c_sr K_sr + c_lr K_lr), 'both' (separate compressions), 'lr' (compress K_lr,
    exact K_sr every Fock -- no SR saving).
    inner: fixed number of Fock builds per outer (incl. the exact one).
    inner_tol: run inner until the inner gate (rms dD < inner_tol, max < 10x) passes.
    adaptive: inner until rms dD < adaptive * (rms of the outer's verification step),
    floored at 1e-6 (Lin's relative inner tolerance)."""
    st0 = dict(sys.stats)
    t0 = time.perf_counter()
    d = d0.copy()
    c = sys.natural_c(d)
    diis, odiis_ = Diis(), Diis()
    log, outer_rms, inner_counts = [], [], []
    e_x = None
    for outer in range(1, max_outer + 1):
        # ---- exact build at D_n ----------------------------------------
        if which == "lr":
            k_sr = sys.k_sr_exact(d)
        else:
            k_sr = sys.k_sr_exact(d)
        k_lr = sys.k_lr(d)
        f, e_x = sys.fock_parts(d, k_sr, k_lr)
        dv, cv = sys.aufbau_c(f)
        ok, rms_v = _gate(dv - d, 0.0)
        outer_rms.append(rms_v)
        log.append("V" if ok else "X")
        if verbose:
            print(f" outer {outer:2d} E {e_x:.10f} verify-rms {rms_v:.2e} "
                  f"{'PASS' if ok else ''}", flush=True)
        if ok:
            break
        # ---- compress ----------------------------------------------------
        t = time.perf_counter()
        if mode in ("anchfit", "acefit"):  # dual level: K_x(D_n) - K_fit(D_n) [+ACE] + K_fit(D)
            kf_n = sys.k_sr_fit(d)
            base = k_sr - kf_n
            a_sr = base if mode == "anchfit" else compress(base, c, sys.s, "ace_indef")
            a_lr = a_tot = None
        elif which == "sr":
            a_sr, a_lr, a_tot = compress(k_sr, c, sys.s, mode), None, None
        elif which == "lr":
            a_sr, a_lr, a_tot = None, compress(k_lr, c, sys.s, mode), None
        elif which == "both":
            a_sr, a_lr = compress(k_sr, c, sys.s, mode), compress(k_lr, c, sys.s, mode)
            a_tot = sys.c_sr * a_sr + sys.c_lr * a_lr
        else:  # joint
            a_tot = compress(sys.c_sr * k_sr + sys.c_lr * k_lr, c, sys.s, mode)
        sys.stats["t_ace"] += time.perf_counter() - t
        if not keep_diis:
            diis.reset()
        x_err = sys.x.T @ (f @ d @ sys.s - sys.s @ d @ f) @ sys.x
        if odiis:  # outer DIIS over exact Fock matrices only; inner DIIS starts fresh
            f_start = odiis_(f, x_err)
            diis.reset()
        # ---- inner loop: first step from the exact Fock --------------------
        e_old = e_x
        ff = f
        tol = inner_tol
        if adaptive is not None:
            tol = max(1e-6, adaptive * rms_v)
        n_in = 0
        while True:
            err = sys.x.T @ (ff @ d @ sys.s - sys.s @ d @ ff) @ sys.x
            if odiis and n_in == 0:
                diis(ff, err)  # seed the inner subspace with the exact Fock
                d_new, c_new = sys.aufbau_c(f_start)
            else:
                d_new, c_new = sys.aufbau_c(diis(ff, err))
            n_in += 1
            if inner is not None and n_in >= inner:
                d, c = d_new, c_new
                break
            if tol is not None:
                rms = float(np.sqrt(np.mean((d_new - d) ** 2)))
                mx = float(np.abs(d_new - d).max())
                if (rms < tol and mx < 10 * tol) or n_in >= max_inner:
                    d, c = d_new, c_new
                    break
            d, c = d_new, c_new
            if mode in ("anchfit", "acefit"):
                ff, e = sys.fock_parts(d, a_sr + sys.k_sr_fit(d))
            elif which == "sr":
                ff, e = sys.fock_parts(d, a_sr)
            elif which == "lr":
                ff, e = sys.fock_parts(d, sys.k_sr_exact(d), a_lr)
            else:
                ff, e = sys.fock_parts(d, None, k_tot=a_tot)
            log.append("c")
            e_old = e
        inner_counts.append(n_in)
    st = {k: sys.stats[k] - st0[k] for k in sys.stats}
    return dict(energy=e_x, d=d, converged=log[-1] == "V", outer=outer,
                exact_sr=st["exact"], lr_builds=st["lr"], fock=st["fock"],
                inner=inner_counts, log="".join(log), outer_rms=outer_rms,
                t_exact=st["t_exact"], t_lr=st["t_lr"], t_j=st["t_j"], t_xc=st["t_xc"],
                t_ace=st["t_ace"], wall=time.perf_counter() - t0)


def exact_scf(sys: Sys, d0, tight=1e-9, max_iter=80, verbose=False):
    """Exact every iteration (few_builds 'X'); records the iteration at which ferric's
    gate first passes (= the baseline count) and continues to rms < tight (reference)."""
    import scf
    diis = Diis()
    d = d0.copy()
    e_old, first = None, None
    t0 = time.perf_counter()
    st0 = dict(sys.stats)
    for it in range(1, max_iter + 1):
        f, e = sys.fock_parts(d, sys.k_sr_exact(d))
        err = sys.x.T @ (f @ d @ sys.s - sys.s @ d @ f) @ sys.x
        d_new, _ = sys.aufbau_c(diis(f, err))
        de = abs(e - e_old) if e_old is not None else np.inf
        ok, rms = _gate(d_new - d, de)
        if verbose:
            print(f"  X it {it:2d} E {e:.10f} rms {rms:.2e}", flush=True)
        if ok and first is None:
            first = dict(iters=it, energy=e, wall=time.perf_counter() - t0,
                         t_exact=sys.stats["t_exact"] - st0["t_exact"],
                         t_lr=sys.stats["t_lr"] - st0["t_lr"],
                         t_j=sys.stats["t_j"] - st0["t_j"], t_xc=sys.stats["t_xc"] - st0["t_xc"])
        e_old, d = e, d_new
        if first is not None and rms < tight:
            break
    f, e = sys.fock_parts(d, sys.k_sr_exact(d))
    return first, d, e, it
