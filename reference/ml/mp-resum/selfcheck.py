"""Verification of the series machinery (run before trusting any table)."""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import dataset as D, resum as R, experiment as X

pts, dropped = X.load_points()
# 1. E0+E1 equals the RHF energy; E2 equals the closed-form MP2 (kappa -> infinity limit of the regulariser)
d1 = max(
    abs(
        D.load(p["label"], p["f"], verbose=False)["ehf_act"]
        + D.load(p["label"], p["f"], verbose=False)["ecore"]
        - D.load(p["label"], p["f"], verbose=False)["ehf"]
    )
    for p in pts
)
d2 = max(abs(R.kappa_mp2(p["num"], p["den"], 1e6) - p["E"][2]) for p in pts)
print(
    f"max |E0+E1+ecore - E_RHF| = {d1:.2e} Eh;  max |closed-form MP2 - E2 from recursion| = {d2:.2e} Eh"
)
assert d1 < 1e-8 and d2 < 1e-9
# 2. convergent series (|s|>1.3 from the Pade poles) sum to the FCI correlation energy
worst = 0.0
n = 0
for p in pts:
    if np.isfinite(p["sing"]["mod"]) and p["sing"]["mod"] > 1.6:
        worst = max(worst, abs(p["E"][2:].sum() - p["fci"]))
        n += 1
print(f"{n} points with |s|>1.6: max |sum_(n<=20) E_n - E_FCI| = {worst:.2e} Eh")
assert worst < 5e-4
# 3. singularity finder recovers a synthetic pole pair buried in a branch cut (not exactly rational, like a real series)
#    f(l) = 1/((1-l/s)(1-l/conj s)) + 0.5*sqrt(1 + l/3),   s = 1.4 exp(0.7 i);  branch point at l = -3
from scipy.special import binom

s0 = 1.4 * np.exp(1j * 0.7)
N = 20
a = np.array([(1 / s0) ** k for k in range(N + 1)])
coef = np.real(np.convolve(a, np.conj(a))[: N + 1]) + 0.5 * np.array(
    [binom(0.5, k) * (1 / 3.0) ** k for k in range(N + 1)]
)
E = np.concatenate([[0.0, 0.0], coef])
sing = R.dominant_singularity(E)
print(
    "synthetic pole 1.4*exp(0.7i) + branch cut at -3: found",
    R.classify(sing),
    sing["pole"],
)
assert abs(sing["mod"] - 1.4) < 0.03 and abs(abs(sing["arg"]) - 0.7) < 0.03
print("selfcheck OK")
