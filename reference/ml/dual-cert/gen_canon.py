"""Canonical (Frobenius-regularised, unique) optimal duals for cached labels.  usage: gen_canon.py SYSTEM [eps]   (maximise g(Y) - eps*||Y||_F^2)"""

import os, sys, glob, numpy as np
import dualcert as dc, systems as S, canon
from gen_labels import OUT

name = sys.argv[1]
eps = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-5
for f in sorted(glob.glob(f"{OUT}/{name}_lowdin_*.npz")):
    d = dict(np.load(f))
    x = float(d["x"])
    g = f.replace(f"{name}_lowdin_", f"canon_{name}_")  # min-Frobenius-penalised dual
    if os.path.exists(g):
        continue
    prob = S.problem(S.system(name, x, with_rdm=False, frame="lowdin"))
    YQ, YG, st = canon.canonicalize(prob, float(d["e_dual"]), norm="fro", eps=eps)
    b = dc.bound(prob, YQ, YG)
    print(
        f"{name} x={x:.3f} {st} canonical bound {b:.8f} (solver dual {float(d['e_dual']):.8f}, loss {1e3 * (float(d['e_dual']) - b):.4f} mEh) tr(Y)={np.trace(YQ) + np.trace(YG):.4f}",
        flush=True,
    )
    np.savez_compressed(g, x=x, YQ=YQ, YG=YG, bound=b)
