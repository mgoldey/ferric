"""Exact LR (erf, ω = 0.3) pair energies e_ij = (ij|erf|ij) of Boys LMOs, all pairs.

E_K = -¼ Σ D D (μλ|νσ) = -Σ_ij e_ij for D = 2 C Cᵀ. One LinK build per LMO j of the rank-1
density C_j C_jᵀ gives column j: e_ij = C_iᵀ K[C_j C_jᵀ] C_i (no fit, no grid). Checkpointed
to .cache/e_<name>_<thresh>.npy (columns done tracked in a sidecar).

    python pairs.py NAME [THRESH=1e-11]
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

import common


def main(name: str, thresh: str = "1e-11"):
    th = float(thresh)
    mol, bs, ints, C = common.setup(name)
    nocc = C.shape[1]
    f = common.CACHE / f"e_{name}_{thresh}.npy"
    meta_f = common.CACHE / f"e_{name}_{thresh}.json"
    e = np.load(f) if f.exists() else np.full((nocc, nocc), np.nan)
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else dict(seconds=0.0, quartets=0)
    t0 = time.perf_counter()
    todo = [j for j in range(nocc) if np.isnan(e[0, j])]
    for n, j in enumerate(todo):
        t = time.perf_counter()
        K, st = ints.link_k(np.outer(C[:, j], C[:, j]), "erf", common.OMEGA, th, screening="csb")
        K = np.asarray(K)
        e[:, j] = np.einsum("mi,mn,ni->i", C, K, C)
        meta["seconds"] += time.perf_counter() - t
        meta["quartets"] += int(st["quartets"])
        if n % 10 == 9 or n == len(todo) - 1:
            np.save(f, e)
            meta_f.write_text(json.dumps(meta))
            print(f"{name} {j+1}/{nocc} {meta['seconds']:.0f}s rss={common.rss():.2f}GB",
                  flush=True)
    E = -float(np.nansum(e))
    meta.update(name=name, thresh=th, nocc=nocc, nao=int(ints.nao), E_pairs=E,
                asym=float(np.abs(e - e.T).max()), threads=2)
    meta_f.write_text(json.dumps(meta))
    print(json.dumps(meta), f"wall {time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
