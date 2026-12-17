"""Q1 fast path: R = 100 bohr only (quad.py's full sweep is slow because of the fits).
Same rules and definitions as quad.py; opt starts at n = 8."""
import json

import numpy as np

import quad as Q

R = 100.0
x = np.concatenate([np.linspace(0, Q.W * R, 4001), np.geomspace(1e-4, Q.W * R, 1000)])
x.sort()
rows = []
for tol in (1e-6, 1e-8, 1e-10):
    row = {"R_bohr": R, "tol": tol}
    row["gl"] = Q.minimal(tol, lambda n: (*Q.gl(n), (0.0, 0)), x)[0]
    row["gl_sq"] = Q.minimal(tol, lambda n: (*Q.gl_sq(n), (0.0, 0)), x)[0]
    best = None
    for u0 in np.linspace(-2.0, -10.0, 17):
        def mk(n, u0=u0):
            s, v = Q.log_gl(n, u0)
            return s, v, Q.best_tail(s, v, x, np.exp(u0))
        n = Q.minimal(tol, mk, x, nmax=70)[0]
        if n and (best is None or n < best[0]):
            best = (n, float(u0))
    row["log_gl"], row["log_gl_u0"] = best if best else (None, None)
    for n in range(8, 30):
        e, s, v = Q.opt_fit(n, x, tol, Q.log_gl(n, -np.log(Q.W * R) - 1.0))
        if e <= tol:
            row["opt"] = n
            row["opt_t"] = (Q.W * s).tolist()
            row["opt_w"] = (Q.W * v * Q.C).tolist()
            break
    print(json.dumps({k: v for k, v in row.items() if k not in ("opt_t", "opt_w")}), flush=True)
    rows.append(row)
with open("results_quad_r100.jsonl", "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
