#!/usr/bin/env python3
"""Multiply-adds of one local CCD iteration on the real pattern, against size.

Only the pattern is computed (ferric's LocalPairs at threshold eps, Coulomb,
sharp mask); no amplitude is solved. With d_ij the virtual domain of pair
(ij) and n_ij = |d_ij|, one iteration with every compound matrix on pair
domains (book/src/16-coupled-cluster/13-local-ccd.md) costs

  ring    6 products   sum_ij n_ij^2 sum_k |d_ik and d_kj|
  dress   G_klij       sum_(kl),(ij) s^2, s = |d_kl and d_ij|
  hh      apply W      sum_(kl),(ij) s^2
  pp      ladder       sum_ij n_ij^4

LinLCCD has hh (bare) and pp; CCD adds ring and dress. The ragged products
and the RI assembly are not counted, nor is the one-body part (sum n^3).

    python scripts/local_ccd_opcount.py testdata/molecules/alkane_8.xyz \
        --frozen-core 8 --eps 1e-3 1e-4 1e-5 --json out.jsonl
"""

import argparse
import json
import time

import ferric
import numpy as np


def counts(pairs):
    no, nv = pairs.n_occ, pairs.n_vir
    idx = pairs.pairs
    D = np.zeros((no, no, nv), np.float32)
    for p, (i, j) in enumerate(idx):
        D[i, j, pairs.virtuals(p)] = 1.0
    n = D.sum(axis=2, dtype=np.float64)
    ring = 0.0
    for k in range(no):
        inter = (D[:, k, :] @ D[k, :, :].T).astype(np.float64)
        ring += float((n * n * inter).sum())
    flat = D[[i for i, _ in idx], [j for _, j in idx]]
    hh = 0.0
    for r0 in range(0, len(idx), 2000):
        s = (flat[r0 : r0 + 2000] @ flat.T).astype(np.float64)
        hh += float((s * s).sum())
    nn = np.array([n[i, j] for i, j in idx])
    return {
        "ring": 6.0 * ring,
        "dress": hh,
        "hh": hh,
        "pp": float((nn**4).sum()),
        "pairs": len(idx),
        "mean_domain": float(nn.mean()),
        "kept_fraction": pairs.kept_fraction,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("xyz")
    ap.add_argument("--basis", default="6-31g")
    ap.add_argument("--aux", default="cc-pvdz-ri")
    ap.add_argument("--frozen-core", type=int, default=0)
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-3, 1e-4, 1e-5])
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--json")
    args = ap.parse_args()
    t0 = time.time()
    mol = ferric.Molecule.from_xyz(args.xyz)
    bs = ferric.BasisSet.bundled(args.basis)
    ax = ferric.BasisSet.bundled(args.aux)
    # RI-JK reference: only the pattern is read from it
    rhf = ferric.run_rhf(mol, bs, df_j_aux=args.jk_aux, df_k_aux=args.jk_aux)
    ints = ferric.AoIntegrals(mol, bs)
    sp = ferric.LocalizedSpaces(
        ints, rhf, frozen_core=args.frozen_core, lambda_boys=10.0
    )
    for eps in args.eps:
        res = counts(ferric.LocalPairs.from_operator(sp, ax, eps))
        res.update(
            xyz=args.xyz,
            basis=args.basis,
            aux=args.aux,
            eps=eps,
            no=sp.n_occ,
            nv=sp.n_vir,
            frozen_core=args.frozen_core,
            seconds=round(time.time() - t0, 1),
        )
        print(
            f"{args.xyz} eps={eps:.0e} no={sp.n_occ} nv={sp.n_vir} kept={res['kept_fraction']:.4f} "
            f"dom={res['mean_domain']:.0f} ring={res['ring']:.3e} dress={res['dress']:.3e} "
            f"hh={res['hh']:.3e} pp={res['pp']:.3e}",
            flush=True,
        )
        if args.json:
            with open(args.json, "a") as fh:
                fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
