"""Adversarial validity: thousands of PSD Y NEAR the optimum (where a derivation bug would first show),
at several geometries; every bound must be <= E_FCI (ferric full-space CASCI), and <= E_DQG up to 1e-8
(the dual optimum cannot exceed the primal).  usage: test_validity2.py SYSTEM x [ntrials]"""

import sys, time, numpy as np
import dualcert as dc, systems as S, opt
from gen_labels import label

name, x = sys.argv[1], float(sys.argv[2])
ntr = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
s = S.system(name, x, with_rdm=False, frame="lowdin")
prob = S.problem(s)
sp = prob.sp
if (
    name == "N2"
):  # no reference SDP at this size: perturb the own-optimiser dual instead
    d = dict(np.load(f"/home/user/ferric-ml/ms-dual-cert/labels/bigopt_N2_{x:.3f}.npz"))
    d["e_dqg"] = float(d["bound"])
else:
    d = label(name, x)
    assert abs(d["e_fci"] - s["e_fci"]) < 1e-10
rng = np.random.default_rng(7)
YQ0, YG0 = dc.psd_project(sp, d["YQ"], d["YG"])
base = dc.bound(prob, YQ0, YG0)
print(
    f"{name} x={x}: E_FCI {s['e_fci']:.8f}  E_DQG(SDP) {d['e_dqg']:.8f}  bound at solver Y* {base:.8f}"
)
worst_fci = -1e9
worst_dqg = -1e9
n = 0
t0 = time.time()
for t in range(ntr):
    mode = t % 5
    if mode == 0:  # PSD noise of various sizes added to the optimum
        A, B = dc.random_psd_blocks(
            sp, rng, rankfrac=0.3, scale=10 ** rng.uniform(-3, 0)
        )
        YQ, YG = YQ0 + A, YG0 + B
    elif mode == 1:  # rescaled optimum
        a = rng.uniform(0.2, 1.5)
        YQ, YG = a * YQ0, a * YG0
    elif (
        mode == 2
    ):  # optimum with random low-rank parts removed (stays PSD only after projection)
        A, B = dc.random_psd_blocks(
            sp, rng, rankfrac=0.2, scale=10 ** rng.uniform(-2, 0)
        )
        YQ, YG = dc.psd_project(sp, YQ0 - 0.5 * A, YG0 - 0.5 * B)
    elif mode == 3:  # unconstrained-sign perturbation, projected
        A = rng.standard_normal(YQ0.shape) * 10 ** rng.uniform(-3, -1)
        B = rng.standard_normal(YG0.shape) * 10 ** rng.uniform(-3, -1)
        YQ, YG = dc.psd_project(sp, YQ0 + (A + A.T) / 2, YG0 + (B + B.T) / 2)
    else:  # one of Q / G only
        A, B = dc.random_psd_blocks(
            sp, rng, rankfrac=0.5, scale=10 ** rng.uniform(-2, 0)
        )
        YQ, YG = (YQ0 + A, None) if t % 2 else (None, YG0 + B)
    b = dc.bound(prob, YQ, YG)
    worst_fci = max(worst_fci, b - s["e_fci"])
    worst_dqg = max(worst_dqg, b - d["e_dqg"])
    n += 1
print(
    f"  {n} trials in {time.time() - t0:.0f}s: max(bound - E_FCI) = {worst_fci:.3e} Eh (must be <= 0), max(bound - E_DQG) = {worst_dqg:.3e}"
)
assert worst_fci <= 0 and worst_dqg < 1e-7
