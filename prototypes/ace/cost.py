"""Wall time of one ACE compression (W = K C, M = C^T W, Cholesky, xi, xi xi^T) and of
applying K_ACE to the occupied block (xi (xi^T C)), single thread, at the (nao, nocc)
of each system. Synthetic SPD K and S-orthonormal C (cost does not depend on values)."""
import json
import time

import numpy as np

from ace import compress

SIZES = {"C8": (202, 33), "sulfa": (297, 66), "C16": (394, 65), "dimerC8": (404, 66),
         "C20": (490, 81), "C32": (778, 129)}
out = {}
rng = np.random.default_rng(0)
for name, (n, o) in SIZES.items():
    a = rng.standard_normal((n, n)) / n
    k = a @ a.T + np.eye(n)
    c = np.linalg.qr(rng.standard_normal((n, o)))[0]
    s = np.eye(n)
    t = time.perf_counter()
    for _ in range(5):
        kace = compress(k, c, s)
    t_c = (time.perf_counter() - t) / 5
    xi = k @ c
    t = time.perf_counter()
    for _ in range(5):
        xi @ (xi.T @ c)
    t_a = (time.perf_counter() - t) / 5
    out[name] = dict(nao=n, nocc=o, compress_s=t_c, apply_occ_s=t_a)
    print(name, n, o, f"compress {t_c*1e3:.1f} ms  apply-to-occ {t_a*1e3:.2f} ms")
open("cost_ace.json", "w").write(json.dumps(out, indent=1))
