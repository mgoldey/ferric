"""How small can the long-range (erf) exchange fitting basis be?

At a converged wB97X/def2-SVP density (exact-SR route), compare the exact
erf exchange energy with density-fitted ones from def2-universal-jkfit and
from copies of it with tight primitives (exponent > cut) or high angular
momentum dropped. The erfc band is fitted with the same bases for contrast.
E_K = -1/4 c tr(D K(D)) for the total density.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

import ferric

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(__file__).with_name(".lr_aux_cache")
XC = "HYB_GGA_XC_WB97X"
OMEGA, C_SR, C_LR = 0.3, 0.157706, 1.0  # wB97X (Chai & Head-Gordon 2008)
AUX = "def2-universal-jkfit"


def density(n: int, mol, bs) -> np.ndarray:
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"D_C{n}.npy"
    if f.exists():
        return np.load(f)
    r = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", screening="csb")
    d = np.asarray(r.density())
    np.save(f, d)
    return d


def trimmed(mol, cut: float, lmax: int) -> tuple[ferric.BasisSet, int]:
    """AUX with primitives of exponent > cut and shells of l > lmax dropped."""
    full = ferric.BasisSet.bundled(AUX)
    elements = {}
    for z in sorted({a for a in mol.atomic_numbers()}):
        shells = []
        for l, _pure, exps, coefs in full.shells(z):
            keep = [(e, c) for e, c in zip(exps, coefs) if e <= cut]
            if l > lmax or not keep:
                continue
            shells.append(
                {
                    "function_type": "gto_spherical" if _pure or l < 2 else "gto_cartesian",
                    "angular_momentum": [l],
                    "exponents": [repr(e) for e, _ in keep],
                    "coefficients": [[repr(c) for _, c in keep]],
                }
            )
        if not shells:  # keep the most diffuse s primitive so every atom has one
            e = min(min(ex) for l, _, ex, _ in full.shells(z) if l == 0)
            shells.append(
                {
                    "function_type": "gto_spherical",
                    "angular_momentum": [0],
                    "exponents": [repr(e)],
                    "coefficients": [["1.0"]],
                }
            )
        elements[str(z)] = {"electron_shells": shells}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"name": f"trim-{cut}-{lmax}", "elements": elements}, fh)
    bs = ferric.BasisSet.from_bse_json(fh.name)
    return bs, bs.n_functions(mol)


def e_k(d: np.ndarray, k: np.ndarray, c: float) -> float:
    return -0.25 * c * float(np.sum(d * k))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cuts", type=float, nargs="+", default=[1e9, 30, 10, 3, 1, 0.3])
    ap.add_argument("--lmax", type=int, nargs="+", default=[9, 2, 1])
    args = ap.parse_args()
    mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/alkane_{args.n}.xyz"))
    bs = ferric.BasisSet.bundled("def2-svp")
    d = density(args.n, mol, bs)
    ints = ferric.AoIntegrals(mol, bs)
    ref = {}
    for op, c in (("erf", C_LR), ("erfc", C_SR)):
        t = time.perf_counter()
        _, k = ints.jk(d, operator=op, omega=OMEGA)
        ref[op] = e_k(d, np.asarray(k), c)
        print(f"exact {op}: E_K = {ref[op]:.8f} ({time.perf_counter()-t:.1f}s)", flush=True)
    print(f"{'cut':>6} {'lmax':>4} {'naux':>6} {'dE_LR uEh':>11} {'dE_SR uEh':>11} {'fit s':>6}")
    for lmax in args.lmax:
        for cut in args.cuts:
            aux, naux = trimmed(mol, cut, lmax)
            t = time.perf_counter()
            row = []
            for op, c in (("erf", C_LR), ("erfc", C_SR)):
                k = ints.df_jk(aux, operator=op, omega=OMEGA).k(d)
                row.append((e_k(d, np.asarray(k), c) - ref[op]) * 1e6)
            cut_s = "all" if cut >= 1e8 else f"{cut:g}"
            print(
                f"{cut_s:>6} {lmax:>4} {naux:>6} {row[0]:>11.4f} {row[1]:>11.2f}"
                f" {time.perf_counter()-t:>6.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
