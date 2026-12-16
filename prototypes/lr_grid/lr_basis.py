"""A long-range (erf) exchange fitting basis whose exponents follow from omega.

ferric fits RI-K for erf in the erf metric, so the fit is a projection in the
inner product <f|g>_erf = int f^(k)* g^(k) 4pi e^{-k^2/4w^2}/k^2 dk. That inner
product is the COULOMB inner product of the smoothed functions g*f, where g is
the normalized Gaussian of exponent b0 = 2 w^2 (its transform e^{-k^2/8w^2},
squared, is the erf factor). Smoothing maps a Gaussian of exponent a to one of
exponent a' = a b0 / (a + b0) < b0. So the fit is "Coulomb-fit the smoothed
pair densities with smoothed aux functions", and every smoothed object has an
exponent in (0, b0): a tight pair density looks, to the fit, like a Gaussian of
exponent ~b0 carrying its multipoles. The aux set is therefore chosen in the
SMOOTHED exponent: a' = b0 * x, x in (0, 1), even-tempered, x_k = x0 / r^k,
mapped back to the raw exponent a = b0 x / (1 - x). Element-independent: one
(L, n_l, x0, r) recipe for every atom.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import ferric

sys.path.insert(0, "/home/user/ferric/prototypes/pao_df")
from lr_aux import AUX, OMEGA, ROOT, XC  # noqa: E402

CACHE = Path(__file__).with_name(".cache_lr_basis")
MOLS = ["alkane_4", "water", "hcl", "hf", "ch3br", "sulfamethoxazole"]


def raw_exponents(x0: float, r: float, n: int, omega: float = OMEGA) -> list[float]:
    b0 = 2 * omega * omega
    xs = [x0 / r**k for k in range(n)]
    return [b0 * x / (1 - x) for x in xs]


def recipe_basis(zs, nl: list[int], x0: float, r: float, x0_l=None, scale=None,
                 nl_h: list[int] | None = None) -> ferric.BasisSet:
    """nl[l] functions of angular momentum l per atom; x0_l optionally overrides x0 per l;
    scale optionally maps z -> multiplier on every raw exponent (atomic size)."""
    elements = {}
    for z in sorted(set(zs)):
        s = 1.0 if scale is None else scale(z)
        shells = []
        for l, n in enumerate(nl_h if (z == 1 and nl_h is not None) else nl):
            if n == 0:
                continue
            xl = x0 if x0_l is None else x0_l[l]
            for a in raw_exponents(xl, r, n):
                shells.append({"function_type": "gto_spherical", "angular_momentum": [l],
                               "exponents": [repr(a * s)], "coefficients": [["1.0"]]})
        elements[str(z)] = {"electron_shells": shells}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"name": "lr-smooth", "elements": elements}, fh)
    return ferric.BasisSet.from_bse_json(fh.name)


def row(z: int) -> int:
    return 1 if z <= 2 else 2 if z <= 10 else 3 if z <= 18 else 4 if z <= 36 else 5


K_ROW = {1: 2, 2: 4}  # rows >= 3: 5


def recipe_nl(z: int) -> list[int]:
    """n_l = k - l for l = 0..min(k-1, 3); k = 2 (H, He), 4 (Li-Ne), 5 (Na and beyond)."""
    k = K_ROW.get(row(z), 5)
    return [k - l for l in range(min(k, 4))]


def omega_basis(zs, x0: float = 0.9, r: float = 1.2, omega: float = OMEGA) -> ferric.BasisSet:
    """THE recipe: per atom, recipe_nl(z) shells per l, smoothed exponents 2w^2 * x0 / r^k."""
    elements = {}
    for z in sorted(set(zs)):
        shells = []
        for l, n in enumerate(recipe_nl(z)):
            for a in raw_exponents(x0, r, n, omega):
                shells.append({"function_type": "gto_spherical", "angular_momentum": [l],
                               "exponents": [repr(a)], "coefficients": [["1.0"]]})
        elements[str(z)] = {"electron_shells": shells}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"name": f"lr-omega-{omega:g}", "elements": elements}, fh)
    return ferric.BasisSet.from_bse_json(fh.name)


def reference(name: str):
    """Molecule, basis, converged density and energy with the FULL jkfit LR fit (cached)."""
    mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/{name}.xyz"))
    bs = ferric.BasisSet.bundled("def2-svp")
    CACHE.mkdir(exist_ok=True)
    fd, fe = CACHE / f"D_{name}.npy", CACHE / f"E_{name}.npy"
    if not fd.exists():
        t = time.perf_counter()
        r = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", screening="csb", df_k_aux=AUX)
        np.save(fd, np.asarray(r.density()))
        np.save(fe, np.array([r.energy]))
        print(f"  [ref SCF {name}: {time.perf_counter() - t:.0f}s]", flush=True)
    return mol, bs, np.load(fd), float(np.load(fe)[0])


class FixedDensity:
    """LR exchange energy error of a fit basis at the reference density, vs the full fit."""

    def __init__(self, name: str):
        self.mol, self.bs, self.D, self.E = reference(name)
        self.ints = ferric.AoIntegrals(self.mol, self.bs)
        self.nfull = ferric.BasisSet.bundled(AUX).n_functions(self.mol)
        self.e0 = self.ek(ferric.BasisSet.bundled(AUX))

    def ek(self, aux) -> float:
        k = np.asarray(self.ints.df_jk(aux, operator="erf", omega=OMEGA).k(self.D))
        return -0.25 * float(np.sum(self.D * k))

    def err(self, aux) -> tuple[float, float]:
        return (self.ek(aux) - self.e0) * 1e6, aux.n_functions(self.mol) / self.nfull


def scf_err(name: str, aux) -> tuple[float, float, float]:
    mol, bs, _, e0 = reference(name)
    t = time.perf_counter()
    e = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", screening="csb", df_k_aux=aux).energy
    nfull = ferric.BasisSet.bundled(AUX).n_functions(mol)
    return (e - e0) * 1e6, aux.n_functions(mol) / nfull, time.perf_counter() - t


def parse_nl(s: str) -> list[int]:
    return [int(c) for c in s.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mols", nargs="+", default=MOLS)
    ap.add_argument("--nl", nargs="+", default=["4,3,3,2"], help="functions per l, e.g. 4,3,3,2")
    ap.add_argument("--nlh", nargs="+", default=["2,1"], help="functions per l on H")
    ap.add_argument("--x0", type=float, nargs="+", default=[0.95])
    ap.add_argument("--r", type=float, nargs="+", default=[2.0])
    ap.add_argument("--scf", action="store_true", help="SCF energy change instead of fixed density")
    a = ap.parse_args()
    for name in a.mols:
        fx = None if a.scf else FixedDensity(name)
        zs = fx.mol.atomic_numbers() if fx else reference(name)[0].atomic_numbers()
        for nl, nlh in [(x, y) for x in a.nl for y in a.nlh]:
            for x0 in a.x0:
                for r in a.r:
                    b = recipe_basis(zs, parse_nl(nl), x0, r, nl_h=parse_nl(nlh))
                    if a.scf:
                        de, fr, t = scf_err(name, b)
                        print(f"{name:>17} nl={nl:>9} H={nlh:>5} x0={x0:<5} r={r:<4} SCF dE={de:9.3f} uEh frac={fr:.3f} [{t:.0f}s]", flush=True)
                    else:
                        de, fr = fx.err(b)
                        print(f"{name:>17} nl={nl:>9} H={nlh:>5} x0={x0:<5} r={r:<4} dE={de:9.3f} uEh frac={fr:.3f}", flush=True)


if __name__ == "__main__":
    main()
