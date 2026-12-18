"""Negative control for the primal-dual agreement check.  Each mutation rescales ONE term of the dual adjoint
(gamma_Q, D_Q, gamma_G, D_G); a wrong adjoint changes the dual value at the SDP-solver's Y* away from the
independently computed primal E_DQG (the bound need not exceed E_FCI there: off its optimum a wrong
functional usually lands BELOW, which is why validity-by-sampling alone is not the evidence).
The term-by-term proof is verify_maps.py (Fock-space brute force)."""

import numpy as np
import dualcert as dc, systems as S
from gen_labels import label

for name, x in (("H4", 1.0), ("H6", 1.0)):
    d = label(name, x)
    s = S.system(name, x, with_rdm=False, frame="lowdin")
    prob = S.problem(s)
    YQ, YG = dc.psd_project(prob.sp, d["YQ"], d["YG"])
    print(
        f"{name} x={x}: E_FCI {s['e_fci']:.6f}  E_DQG {d['e_dqg']:.6f}  true-adjoint bound at Y* {dc.bound(prob, YQ, YG):.6f}"
    )
    for label_, mut in [
        ("gamma_Q term x1.02", (1.02, 1, 1, 1)),
        ("D_Q term x1.02", (1, 1.02, 1, 1)),
        ("gamma_G term x1.02", (1, 1, 1.02, 1)),
        ("D_G term x1.02", (1, 1, 1, 1.02)),
        ("gamma_Q sign flipped", (-1, 1, 1, 1)),
        ("D_G sign flipped", (1, 1, 1, -1)),
        ("gamma_G term x0.98", (1, 1, 0.98, 1)),
        ("D_Q term x0.98", (1, 0.98, 1, 1)),
    ]:
        b = dc.bound(prob, YQ, YG, _mut=mut)
        dd = 1e3 * (b - d["e_dqg"])
        print(
            f"   {label_:24s}: dual {b:.6f}  dual - E_DQG(primal) = {dd:+11.3f} mEh -> {'detected (|diff| > 0.1 mEh)' if abs(dd) > 0.1 else 'NOT detected at this Y*'}"
            f"{'   [> E_FCI]' if b > s['e_fci'] else ''}"
        )
