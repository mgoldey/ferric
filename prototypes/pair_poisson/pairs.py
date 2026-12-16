"""Exact LR (erf, ω = 0.3) pair energies e_ij = (ij|erf|ij) of Boys LMOs, all pairs.

E_K = -¼ Σ D D (μλ|νσ) = -Σ_ij e_ij for D = 2 C Cᵀ. One LinK build per LMO j of the rank-1
density C_j C_jᵀ gives column j: e_ij = C_iᵀ K[C_j C_jᵀ] C_i (no fit, no grid). Checkpointed
to .cache/e_<name>_<thresh>.npy (columns done tracked in a sidecar).

    python pairs.py NAME [THRESH=1e-11] [NSAMPLE]

With NSAMPLE, only that many columns j are built (W64: a full set would take ~3 h on the
shared box): LMOs sorted by centroid distance from the cluster centre and taken at even
strides, so the sample runs from the core of the cluster to its surface. A column is exact
for its LMO (partners of j = column j), so per-LMO statistics are sampled, not approximated.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

import common


def sample_columns(ints, C, nsample):
    d = np.asarray(ints.dipole(origin=[0.0, 0.0, 0.0]))
    cent = np.einsum("xmn,mi,ni->ix", d, C, C)
    r = np.linalg.norm(cent - cent.mean(0), axis=1)
    order = np.argsort(r)
    pick = order[np.round(np.linspace(0, len(order) - 1, nsample)).astype(int)]
    return sorted(set(int(x) for x in pick))


def main(name: str, thresh: str = "1e-11", nsample: str | None = None):
    th = float(thresh)
    mol, bs, ints, C = common.setup(name)
    nocc = C.shape[1]
    f = common.CACHE / f"e_{name}_{thresh}.npy"
    meta_f = common.CACHE / f"e_{name}_{thresh}.json"
    e = np.load(f) if f.exists() else np.full((nocc, nocc), np.nan)
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else dict(seconds=0.0, quartets=0)
    t0 = time.perf_counter()
    cols = sample_columns(ints, C, int(nsample)) if nsample else range(nocc)
    todo = [j for j in cols if np.isnan(e[0, j])]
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
    done = ~np.isnan(e[0])
    E = -float(np.nansum(e)) if done.all() else None
    meta.update(name=name, thresh=th, nocc=nocc, nao=int(ints.nao), E_pairs=E,
                asym=float(np.nanmax(np.abs(e - e.T))) if done.all() else None,
                columns=int(done.sum()), threads=2)
    meta_f.write_text(json.dumps(meta))
    print(json.dumps(meta), f"wall {time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
