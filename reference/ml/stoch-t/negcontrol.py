"""Negative control: the SAME control variate fit on the draws it then corrects (no cross-fitting) is biased.
usage: negcontrol.py n frac [R]"""

import numpy as np, sys
from stt_est import *

n = sys.argv[1]
f = float(sys.argv[2])
R = int(sys.argv[3]) if len(sys.argv) > 3 else 500
pop = load(n)
N = pop["N"]
E = pop["E"]
p = mixture(pop["prox"]["tv"])
M = calibrate_M(pop["prox"]["tv"], f * N, False)
rng = np.random.default_rng(5)
print("system", n, "N", N, "M", M, "R", R, "E_(T) %.6f" % E)
for model, ft in (("lin", "tv"), ("krr", "tv")):
    ins, cf = [], []
    for _ in range(R):
        draw = rng.choice(N, size=M, p=p)
        g = pop["w"] * make_g(model, pop["X"][ft], pop["e"], draw)
        ins.append(
            g.sum() + np.mean((pop["y"][draw] - g[draw]) / p[draw])
        )  # fit and correct on the same draws
        cf.append(est_cv(pop, p, M, rng, model, ft, 5)[0])
    for lab, v in (("in-sample (WRONG)", ins), ("5-fold cross-fit", cf)):
        v = np.array(v) - E
        print(
            "%-4s %-18s bias %+.2e +- %.1e (%.1f sigma)  rmse %.2e"
            % (
                model,
                lab,
                v.mean(),
                v.std() / np.sqrt(R),
                v.mean() / (v.std() / np.sqrt(R)),
                np.sqrt(np.mean(v**2)),
            )
        )
