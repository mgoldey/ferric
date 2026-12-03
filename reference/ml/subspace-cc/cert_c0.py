"""One-build certificate: at the interpolated amplitudes T(c0) (no Galerkin solve), with the
interpolated Lambda(c0) = sum c0_k Lambda_k,  E_exact - E(T) ~ <Lambda(c0)|R(T)>  costs the SAME
single residual build that gives E.  python cert_c0.py <scan> K  -> results/cert_c0_<scan>.json
"""

import sys, os, json
import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "learned-cc")
)
import importlib.util

spec = importlib.util.spec_from_file_location(
    "sub_experiment",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment.py"),
)
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
from sscc import *

scan = sys.argv[1]
Ks = [int(a) for a in sys.argv[2:]] or [3, 4, 5]
X.NFC = 2 if scan.startswith("n2") else 1
X.BASIS = "cc-pvdz" if scan.endswith("ccpvdz") else "6-31g"
name, builder, test, train, _r = X.SCANS[scan]()
res = {}
for K in Ks:
    xs = train(K)
    snaps = [
        X.get_snapshot(
            "%s_%d_%d_%s" % (scan, K, k, "_".join("%.4f" % v for v in x)), builder(x)
        )
        for k, x in enumerate(xs)
    ]
    rows = []
    for x in test:
        P = Problem(builder(x), bs_name=X.BASIS, nfc=X.NFC)
        ref = solve_ccsd(P.H, tol=1e-10)
        Ts, Ls = [], []
        for Ps, T, L, _e in snaps:
            Wo, Wv = procrustes_rotations(Ps, P)
            Ts.append(transport(T, Wo, Wv))
            Ls.append(transport(L, Wo, Wv))
        c0 = cardinal(x, xs)
        t1, t2 = combine(c0, Ts)
        e, R1, R2 = residuals(P.H, t1, t2, W1)
        L1, L2 = combine(c0, Ls)
        rows.append(dict(x=x.tolist(), truth=ref["e"] - e, cert=pair(L1, L2, R1, R2)))
    res[str(K)] = rows
    t = np.array([r["truth"] for r in rows])
    c = np.array([r["cert"] for r in rows])
    m = np.abs(t) > 1e-6
    q = c[m] / t[m]
    print(
        "%s K=%d: max|err(c0)| %.4f mEh; max|E_exact-E-cert| %.5f mEh; points with |err|>1 uEh: %d, cert/true median %.2f range %.2f..%.2f, within 3x: %d/%d"
        % (
            scan,
            K,
            1e3 * np.abs(t).max(),
            1e3 * np.abs(t - c).max(),
            m.sum(),
            np.median(q),
            q.min(),
            q.max(),
            int(np.sum((q > 1 / 3) & (q < 3))),
            m.sum(),
        ),
        flush=True,
    )
json.dump(
    res,
    open(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "results",
            "cert_c0_%s.json" % scan,
        ),
        "w",
    ),
)
