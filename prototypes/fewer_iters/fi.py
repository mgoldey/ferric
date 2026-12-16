"""wB97X/def2-SVP closed-shell KS pieces from ferric, for any xyz, at two levels.

EXACT Fock (what one 'full-accuracy build' means here; the few_builds operator):
  J      split-RI-J, def2-universal-jkfit (ferric's default RI-J)
  K_erf  fitted, def2-universal-jkfit trimmed to exponents <= 1 (pao_df; 0.25 uEh at C20)
  K_erfc exact, LinK + CSB at 1e-12 (rsh_sr_exchange="link")
  V_xc   run_dft's production grid (75x110 nwchem-radial)
CHEAP Fock (the model level; `level` picks which pieces respond):
  J      same RI-J (cheap already; measured)
  K_erf  same fit, or frozen
  K_erfc density-fitted (jkfit), or frozen
  V_xc   a coarse grid (grid_radial, grid_angular)
Every build is counted and timed per component.

K of a symmetric D through df_mo_batches on a factor of D (no stored 3-index tensor).
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np

import ferric

ROOT = Path("/home/user/ferric")
HERE = Path(__file__).resolve().parent
XC = "HYB_GGA_XC_WB97X"
AUX = "def2-universal-jkfit"
LINK_THRESH = 1e-12


def mol_path(name: str) -> Path:
    if name.startswith("C") and name[1:].isdigit():
        return ROOT / f"testdata/molecules/alkane_{name[1:]}.xyz"
    if name.startswith("W") and name[1:].isdigit():
        return HERE / f"geom/water_{name[1:]}.xyz"
    if name == "SMX":
        return ROOT / "testdata/molecules/sulfamethoxazole.xyz"
    return Path(name)


def factor(d, tol=1e-11):
    w, u = np.linalg.eigh(0.5 * (d + d.T))
    big = max(np.abs(w).max() if w.size else 0.0, 1e-30)
    pos, neg = w > tol * big, w < -tol * big
    return u[:, pos] * np.sqrt(w[pos]), u[:, neg] * np.sqrt(-w[neg])


class Sys:
    def __init__(self, name: str, basis: str = "def2-svp", mol=None, max_gb: float = 0.4,
                 lr_trim: float = 1.0, xc_cheap=(40, 50), sr_fit_aux: str = AUX):
        from lr_aux import trimmed

        self.name = name
        self.mol = mol if mol is not None else ferric.Molecule.from_xyz(str(mol_path(name)))
        self.bs = ferric.BasisSet.bundled(basis)
        self.aux = ferric.BasisSet.bundled(AUX)
        self.lr_aux = trimmed(self.mol, lr_trim, 9)[0] if lr_trim else self.aux
        self.sr_aux = ferric.BasisSet.bundled(sr_fit_aux)
        # the 'lite' model's cheaper fits (resp.py: response errors 5e-5 / 2.5e-5 at C8)
        self.lr03 = trimmed(self.mol, 0.3, 9)[0]
        self.small_aux = ferric.BasisSet.bundled("def2-svp-rifit")
        self.ints = ferric.AoIntegrals(self.mol, self.bs)
        self.nao, self.nocc = self.ints.nao, self.ints.nelec // 2
        self.s, self.h = self.ints.overlap(), self.ints.hcore()
        self.enuc = self.ints.nuclear_repulsion()
        w, u = np.linalg.eigh(self.s)
        self.x = u / np.sqrt(w)
        self.xcf = self.ints.xc_functional(XC)
        self.xc_cheap = xc_cheap
        self._xcc = None
        self.c_sr, self.c_lr, self.omega = self.xcf.exchange_mix
        self.jb = self.ints.split_ri_j(self.aux)
        self.eye = np.eye(self.nao)
        self.max_gb = max_gb
        self.t = {}
        self.n = {"exact": 0, "cheap": 0}

    def _tick(self, key, t0):
        self.t[key] = self.t.get(key, 0.0) + time.perf_counter() - t0

    # ---- components -----------------------------------------------------
    def k_fit(self, d, op, aux):
        k = np.zeros((self.nao, self.nao))
        for sign, c in zip((1.0, -1.0), factor(d)):
            if c.shape[1] == 0:
                continue
            for _i0, _i1, b in self.ints.df_mo_batches(aux, c, self.eye, max_gb=self.max_gb,
                                                        operator=op, omega=self.omega):
                x = np.asarray(b).reshape(-1, self.nao)
                k += sign * (x.T @ x)
        return k

    def j(self, d):
        t0 = time.perf_counter()
        r = np.asarray(self.jb.j(d))
        self._tick("j", t0)
        return r

    def k_lr(self, d, aux=None):
        t0 = time.perf_counter()
        r = self.k_fit(d, "erf", aux or self.lr_aux)
        self._tick("k_lr", t0)
        return r

    def k_sr_exact(self, d):
        t0 = time.perf_counter()
        k, _st = self.ints.link_k(d, operator="erfc", omega=self.omega, thresh=LINK_THRESH,
                                  screening="csb")
        self._tick("k_sr_exact", t0)
        return np.asarray(k)

    def k_sr_fit(self, d, aux=None):
        t0 = time.perf_counter()
        r = self.k_fit(d, "erfc", aux or self.sr_aux)
        self._tick("k_sr_fit", t0)
        return r

    def k_sr_delta(self, dd, kappa):
        """SR exchange of a density CHANGE by LinK + CSB with an absolute threshold
        kappa * rms(dd): LinK's density-weighted screen is homogeneous in dd, so the
        relative accuracy is fixed while the cost falls with |dd| (link_delta.py).
        Timed as part of the cheap build."""
        t0 = time.perf_counter()
        th = max(kappa * float(np.sqrt(np.mean(dd ** 2))), 1e-14)
        k, _st = self.ints.link_k(dd, operator="erfc", omega=self.omega, thresh=th,
                                  screening="csb")
        self._tick("F_cheap", t0)
        self._tick("k_sr_delta", t0)
        return np.asarray(k)

    def vxc(self, d, cheap=False):
        t0 = time.perf_counter()
        if cheap:
            if self._xcc is None:
                r, a = self.xc_cheap
                self._xcc = self.ints.xc_functional(XC, grid_radial=r, grid_angular=a,
                                                    grid_prune="none")
            e, v = self._xcc.eval(d)
            self._tick("xc_cheap", t0)
        else:
            e, v = self.xcf.eval(d)
            self._tick("xc", t0)
        return float(e), np.asarray(v)

    # ---- assembly -------------------------------------------------------
    def _assemble(self, d, j, ksr, klr, exc, vxc):
        k = self.c_sr * ksr + self.c_lr * klr
        f = self.h + j - 0.5 * k + vxc
        e = (float(np.sum(d * self.h)) + 0.5 * float(np.sum(d * j))
             - 0.25 * float(np.sum(d * k)) + exc + self.enuc)
        return f, e

    def fock_exact(self, d):
        t0 = time.perf_counter()
        self.n["exact"] += 1
        exc, vxc = self.vxc(d)
        r = self._assemble(d, self.j(d), self.k_sr_exact(d), self.k_lr(d), exc, vxc)
        self._tick("F_exact", t0)
        return r

    def fock_cheap(self, d, level: str):
        """level: 'lite' K_erfc fitted (def2-svp-rifit), K_erf fitted (jkfit exponents
                  <= 0.3), production XC, same J  -- the default model
                  'litenosr' the same with K_erfc frozen (no fit: scalable pieces only)
                  'fit'  K_erfc fitted (jkfit), K_erf fitted, coarse XC grid
                  'nosr' K_erfc frozen (0 response here), K_erf fitted, coarse XC
                  'nok'  both K frozen, coarse XC
           suffix 'fx' (fitfx, nosrfx, nokfx): the production XC grid instead.
        Frozen pieces contribute 0 here; the anchored model adds them back at D_a."""
        t0 = time.perf_counter()
        self.n["cheap"] += 1
        z = np.zeros_like(d)
        if level in ("lite", "litenosr"):
            exc, vxc = self.vxc(d)
            ksr = self.k_sr_fit(d, self.small_aux) if level == "lite" else z
            klr = self.k_lr(d, self.lr03)
            r = self._assemble(d, self.j(d), ksr, klr, exc, vxc)
            self._tick("F_cheap", t0)
            return r
        base, fine = (level[:-2], True) if level.endswith("fx") else (level, False)
        exc, vxc = self.vxc(d, cheap=not fine)
        ksr = self.k_sr_fit(d) if base == "fit" else z
        klr = self.k_lr(d) if base in ("fit", "nosr") else z
        r = self._assemble(d, self.j(d), ksr, klr, exc, vxc)
        self._tick("F_cheap", t0)
        return r

    def aufbau(self, f):
        e, u = np.linalg.eigh(self.x.T @ f @ self.x)
        c = (self.x @ u)[:, : self.nocc]
        return 2.0 * c @ c.T, e


def minao_guess(sys: Sys) -> np.ndarray:
    """ferric's default (MINAO) guess density, captured through fock_hook."""
    seen = []

    def hook(d):
        if not seen:
            seen.append(np.array(d))
        return 0.0, np.zeros_like(d)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ferric.run_rhf(sys.mol, sys.bs, max_iter=1, fock_hook=hook, eri="direct")
    return seen[0]
