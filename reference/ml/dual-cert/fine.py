"""Small-dR transfer (does the loss scale linearly with dR, i.e. is the dual a kink?).  usage: fine.py SYS xa xb [xc ...]
Y* canonical at the FIRST geometry is evaluated at each later one; with 3 geometries a/b/c also prints the
midpoint-interpolation prediction of the middle one from the outer two."""

import sys, numpy as np
import dualcert as dc, systems as S
from transfer import load, metrics

name = sys.argv[1]
xs = [float(v) for v in sys.argv[2:]]
L = load(name)
sp = None
for xb in xs[1:]:
    prob = S.problem(S.system(name, xb, with_rdm=False, frame="lowdin"))
    sp = prob.sp
    YQ, YG = dc.psd_project(sp, L[xs[0]]["YQ"], L[xs[0]]["YG"])
    m = metrics(L[xb], dc.bound(prob, YQ, YG))
    print(
        f"{name}: Y*({xs[0]}) -> {xb}  dR={xb - xs[0]:.3f}  loss {m['loss_mEh']:.2f} mEh  (gap {m['gap_mEh']:.2f} mEh)"
    )
if len(xs) == 3:
    xa, xb, xc = xs
    t = (xb - xa) / (xc - xa)
    prob = S.problem(S.system(name, xb, with_rdm=False, frame="lowdin"))
    YQ = (1 - t) * L[xa]["YQ"] + t * L[xc]["YQ"]
    YG = (1 - t) * L[xa]["YG"] + t * L[xc]["YG"]
    m = metrics(L[xb], dc.bound(prob, YQ, YG))
    print(f"{name}: interpolation of {xa},{xc} -> {xb}: loss {m['loss_mEh']:.2f} mEh")
