"""Shared blocks: a wB97X/def2-SVP closed-shell KS-SCF built from ferric pieces.

F = h + J - 0.5 (c_sr K_erfc + c_lr K_erf) + V_xc, exactly the split run_dft uses
with rsh_sr_exchange="link": J fitted (def2-universal-jkfit), K_erf fitted (same
basis), K_erfc exact by LinK + CSB. Every exact LinK call is counted.

The fitted pieces never store a 3-index AO tensor: K of a symmetric D comes from
df_mo(aux, c, 1) on a factor of D (D = c+ c+^T - c- c-^T), memory naux*rank*nao.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import ferric

ROOT = Path("/home/user/ferric")
XC = "HYB_GGA_XC_WB97X"
AUX = "def2-universal-jkfit"
LINK_THRESH = 1e-12  # ferric's default integral_thresh


def factor(d: np.ndarray, tol: float = 1e-11) -> tuple[np.ndarray, np.ndarray]:
    w, u = np.linalg.eigh(0.5 * (d + d.T))
    big = np.abs(w).max() if w.size else 0.0
    pos, neg = w > tol * max(big, 1e-30), w < -tol * max(big, 1e-30)
    return u[:, pos] * np.sqrt(w[pos]), u[:, neg] * np.sqrt(-w[neg])


class System:
    def __init__(self, n: int, basis: str = "def2-svp"):
        self.n = n
        self.mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/alkane_{n}.xyz"))
        self.bs = ferric.BasisSet.bundled(basis)
        self.aux = ferric.BasisSet.bundled(AUX)
        self.ints = ferric.AoIntegrals(self.mol, self.bs)
        self.nao = self.ints.nao
        self.nocc = self.ints.nelec // 2
        self.s = self.ints.overlap()
        self.h = self.ints.hcore()
        self.enuc = self.ints.nuclear_repulsion()
        w, u = np.linalg.eigh(self.s)
        self.x = u / np.sqrt(w)
        self.xcf = self.ints.xc_functional(XC)
        self.c_sr, self.c_lr, self.omega = self.xcf.exchange_mix
        self.jb = self.ints.split_ri_j(self.aux)
        self.eye = np.eye(self.nao)
        self.stats = {"exact": 0, "cheap": 0, "t_exact": 0.0, "t_cheap": 0.0,
                      "t_lr": 0.0, "t_j": 0.0, "t_xc": 0.0, "quartets": 0}

    # ---- builders -------------------------------------------------------
    def k_fit(self, d: np.ndarray, op: str, aux=None) -> np.ndarray:
        aux = aux or self.aux
        k = np.zeros((self.nao, self.nao))
        for sign, c in zip((1.0, -1.0), factor(d)):
            if c.shape[1] == 0:
                continue
            for i0 in range(0, c.shape[1], 64):
                b = self.ints.df_mo(aux, c[:, i0:i0 + 64], self.eye, op, self.omega)
                x = b.reshape(-1, self.nao)
                k += sign * (x.T @ x)
        return k

    def k_sr_exact(self, d: np.ndarray, thresh: float = LINK_THRESH) -> np.ndarray:
        t = time.perf_counter()
        k, st = self.ints.link_k(d, operator="erfc", omega=self.omega, thresh=thresh,
                                 screening="csb")
        self.stats["t_exact"] += time.perf_counter() - t
        self.stats["exact"] += 1
        self.stats["quartets"] += st["quartets"]
        return np.asarray(k)

    def k_lr(self, d: np.ndarray) -> np.ndarray:
        t = time.perf_counter()
        k = self.k_fit(d, "erf")
        self.stats["t_lr"] += time.perf_counter() - t
        return k

    def j(self, d: np.ndarray) -> np.ndarray:
        t = time.perf_counter()
        r = np.asarray(self.jb.j(d))
        self.stats["t_j"] += time.perf_counter() - t
        return r

    def vxc(self, d: np.ndarray) -> tuple[float, np.ndarray]:
        t = time.perf_counter()
        e, v = self.xcf.eval(d)
        self.stats["t_xc"] += time.perf_counter() - t
        return float(e), np.asarray(v)

    # ---- assembly -------------------------------------------------------
    def fock(self, d: np.ndarray, k_sr: np.ndarray) -> tuple[np.ndarray, float]:
        """F and E of total density d, given the short-range K to use."""
        j = self.j(d)
        klr = self.k_lr(d)
        exc, vxc = self.vxc(d)
        k = self.c_sr * k_sr + self.c_lr * klr
        f = self.h + j - 0.5 * k + vxc
        e = (float(np.sum(d * self.h)) + 0.5 * float(np.sum(d * j))
             - 0.25 * float(np.sum(d * k)) + exc + self.enuc)
        return f, e

    def energy_exact(self, d: np.ndarray) -> float:
        """E[D] with an exact SR exchange build (counted)."""
        return self.fock(d, self.k_sr_exact(d))[1]

    def aufbau(self, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e, u = np.linalg.eigh(self.x.T @ f @ self.x)
        c = (self.x @ u)[:, : self.nocc]
        return 2.0 * c @ c.T, e


def minao_guess(sys: System) -> np.ndarray:
    """ferric's own default (MINAO) guess density, captured through fock_hook."""
    seen = []

    def hook(d):
        if not seen:
            seen.append(np.array(d))
        return 0.0, np.zeros_like(d)

    try:
        ferric.run_dft(sys.mol, sys.bs, XC, max_iter=1, fock_hook=hook)
    except Exception:  # noqa: BLE001 -- max_iter=1 does not converge; only the guess matters
        pass
    return seen[0]
