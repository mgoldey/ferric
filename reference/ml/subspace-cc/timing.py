"""Wall-clock per test point: integrals+SCF vs one residual build vs a full CCSD solve vs transport.
python timing.py   (1 BLAS thread; machine shared with other jobs, so indicative only)"""

import sys, os, time
import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "learned-cc")
)
from sscc import *
import geoms

for name, mk, nfc in (("H2O", lambda r: geoms.h2o(r, 104.52), 1), ("N2", geoms.n2, 2)):
    r0 = 0.9572 if name == "H2O" else 1.098
    t = time.time()
    A = Problem(mk(r0), nfc=nfc)
    tp = time.time() - t
    t = time.time()
    B = Problem(mk(r0 * 1.05), nfc=nfc)
    tp = time.time() - t
    t = time.time()
    ref = solve_ccsd(B.H, tol=1e-9)
    tc = time.time() - t
    ra = solve_ccsd(A.H)
    t = time.time()
    Wo, Wv = procrustes_rotations(A, B)
    T = transport((ra["t1"], ra["t2"]), Wo, Wv)
    tt = time.time() - t
    t = time.time()
    [residuals(B.H, T[0], T[1], W1) for _ in range(5)]
    tr = (time.time() - t) / 5
    print(
        "%s nbf_active=%d no,nv=%d,%d: Problem(SCF+AO2MO) %.3fs | full CCSD solve %.3fs (%d iters) | one residual build %.4fs | transport %.4fs"
        % (name, B.nact, B.no, B.nv, tp, tc, ref["iters"], tr, tt)
    )
