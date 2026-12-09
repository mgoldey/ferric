"""Cost of one certified bound (adjoint assembly + 3 eigh) vs the reference SDP solve time (cached labels)."""

import time, numpy as np
import dualcert as dc, systems as S
from gen_labels import OUT

cases = [("H4", 1.0), ("H6", 1.0), ("LiH", 1.6), ("H2O", 1.0), ("N2", 1.1)]
print(
    "system  n_spin_orb  geminals  one-shot bound (ms, 1 thread)   reference SDP (Clarabel, s; loaded 4-core box)"
)
for name, x in cases:
    s = S.system(name, x, with_rdm=False, frame="lowdin")
    prob = S.problem(s)
    sp = prob.sp
    rng = np.random.default_rng(0)
    YQ, YG = dc.random_psd_blocks(sp, rng, rankfrac=0.1, scale=0.1)
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        dc.bound(prob, YQ, YG)
        ts.append(time.perf_counter() - t)
    import os

    f = f"{OUT}/{name}_lowdin_{x:.3f}.npz"
    sdp = f"{float(np.load(f)['t']):.0f}" if os.path.exists(f) else "n/a"
    print(f"{name:5s} {sp.n:8d} {sp.ng:10d} {1e3 * min(ts):20.1f} {sdp:>30s}")
