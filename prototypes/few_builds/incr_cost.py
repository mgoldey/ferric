"""Is an incremental exact LinK build (of D_n - D_{n-1}) already cheap?

Runs the exact-every-iteration loop on C<n> from MINAO, then times
link_k(D_n) against link_k(D_n - D_{n-1}) at the same threshold, and counts quartets.
"""
import sys as _s
import time

import numpy as np

from fb import System, minao_guess
from scf import run

n = int(_s.argv[1]) if len(_s.argv) > 1 else 8
s = System(n)
ds = []
r = run(s, minao_guess(s), "exact", keep=ds, verbose=True)
np.save(f"D_C{n}_exact.npy", r["d"])
print(f"C{n}: {r['iters']} iters, E {r['e_loop']:.10f}")
for i in (1, 2, 4, 6, len(ds) - 1):
    for lab, d in (("D_n", ds[i]), ("dD", ds[i] - ds[i - 1])):
        t = time.perf_counter()
        _, st = s.ints.link_k(d, operator="erfc", omega=s.omega, thresh=1e-12, screening="csb")
        print(f"  it {i+1:2d} {lab:4s} max|.| {np.abs(d).max():.1e} quartets {st['quartets']:>10d}"
              f" {time.perf_counter()-t:6.2f}s", flush=True)
