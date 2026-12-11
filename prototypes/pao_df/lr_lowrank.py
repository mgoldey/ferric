"""Low-rank long-range exchange: how many fitted modes does erf(w r)/r need?

(mn|erf|ls) ~ (mn|P) [V^-1 W V^-1]_PQ (Q|ls), V = Coulomb metric, W = erf
metric over the same aux basis. M = V^-1/2 W V^-1/2 is PSD; keep its top r
eigenpairs and store r x n^2 numbers instead of naux x n^2. Measures the erf
exchange-energy error against the exact erf K at a converged wB97X density.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import ferric

ROOT = Path(__file__).resolve().parents[2]
OMEGA, C_LR = 0.3, 1.0
CACHE = Path(__file__).with_name(".lr_aux_cache")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--aux", default="def2-universal-jkfit")
    args = ap.parse_args()
    mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/alkane_{args.n}.xyz"))
    bs = ferric.BasisSet.bundled("def2-svp")
    aux = ferric.BasisSet.bundled(args.aux)
    f = CACHE / f"D_C{args.n}.npy"
    if f.exists():
        d = np.load(f)
    else:
        CACHE.mkdir(exist_ok=True)
        r = ferric.run_dft(mol, bs, "HYB_GGA_XC_WB97X", rsh_sr_exchange="link", screening="csb")
        d = np.asarray(r.density())
        np.save(f, d)
    ints = ferric.AoIntegrals(mol, bs)
    _, k = ints.jk(d, operator="erf", omega=OMEGA)
    e_ref = -0.25 * C_LR * float(np.sum(d * k))
    b = np.asarray(ferric.compute_eri3(mol, bs, aux))  # (naux, n, n)
    naux, n = b.shape[0], b.shape[1]
    v = ferric.compute_metric_2c(mol, bs, aux)
    w = ferric.compute_metric_2c(mol, bs, aux, operator="erf", omega=OMEGA)
    sv, uv = np.linalg.eigh(v)
    keep = sv > 1e-10 * sv[-1]
    vih = (uv[:, keep] / np.sqrt(sv[keep])) @ uv[:, keep].T
    m = vih @ w @ vih
    s, u = np.linalg.eigh(m)
    order = np.argsort(s)[::-1]
    s, u = s[order], u[:, order]
    t = np.einsum("pq,qmn->pmn", (vih @ u).T, b, optimize=True)  # modes x n x n
    # E_K = -1/4 c sum_k s_k tr(D T_k D T_k)
    contrib = np.array([s[i] * float(np.sum((d @ t[i]) * (d @ t[i]).T)) for i in range(len(s))])
    e_cum = -0.25 * C_LR * np.cumsum(contrib)
    print(f"C{args.n}: n={n} naux={naux} exact E_K(erf) = {e_ref:.8f}")
    print(f"full-rank fit error {1e6*(e_cum[-1]-e_ref):.3f} uEh")
    print(f"{'rank':>6} {'rank/naux':>9} {'s_r/s_1':>9} {'dE uEh':>12}")
    for r in sorted({int(x) for x in np.geomspace(4, naux, 14)} | {naux}):
        print(f"{r:>6} {r/naux:>9.3f} {s[r-1]/s[0]:>9.1e} {1e6*(e_cum[r-1]-e_ref):>12.3f}")


if __name__ == "__main__":
    main()
