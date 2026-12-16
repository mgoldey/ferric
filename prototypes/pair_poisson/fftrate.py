"""FFT rates for the pair-Poisson cost model (2 threads), written to results_fftrate.jsonl.

1. ferric's compiled grid_scf Hockney path (`grid_lr_coulomb`, PR #795) with eps = 1e6, so no
   primitive pair is collocated and build() is the isolated FFT convolution alone:
   seconds per (padded points · log2 padded points).
2. scipy.fft rfftn + irfftn (workers=2) on small padded boxes, the per-pair size range,
   where per-call overhead matters: fitted t = a · N log2 N + t0.
"""

from __future__ import annotations

import json
import time

import numpy as np
import scipy.fft as sf

import common
import ferric
import systems


def ferric_rate(name, h):
    mol, bs = systems.molecule(name), systems.basis()
    ints = ferric.AoIntegrals(mol, bs)
    g = ints.grid_lr_coulomb(common.OMEGA, h, margin=10.0, eps=1e6)
    D = np.zeros((ints.nao, ints.nao))
    g.build(D)
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        g.build(D)
        ts.append(time.perf_counter() - t)
    npad = int(np.prod(g.padded_shape))
    t = min(ts)
    return dict(kind="ferric_fft", name=name, h=h, shape=list(g.shape),
                padded=list(g.padded_shape), seconds=t, ns_per_nlogn=1e9 * t / (npad * np.log2(npad)))


def scipy_rate():
    rows = []
    for n in (16, 24, 32, 40, 48, 64, 80, 96):
        shp = (n, n, n)
        a = np.random.default_rng(0).standard_normal(shp)
        k = sf.rfftn(a, workers=2)
        ts = []
        for _ in range(5 if n <= 64 else 2):
            t = time.perf_counter()
            f = sf.rfftn(a, workers=2)
            f *= k
            sf.irfftn(f, s=shp, workers=2)
            ts.append(time.perf_counter() - t)
        N = n**3
        rows.append(dict(kind="scipy_fft", n=n, padded=N, seconds=min(ts),
                         ns_per_nlogn=1e9 * min(ts) / (N * np.log2(N))))
    return rows


def main():
    rows = scipy_rate()
    for name in ("W16", "W32", "W64"):
        for h in (1.0, 1.2):
            rows.append(ferric_rate(name, h))
    with open(common.HERE / "results_fftrate.jsonl", "w") as f:
        for r in rows:
            print(json.dumps(r), flush=True)
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
