import sys

sys.path.insert(0, ".")
import numpy as np
from scipy.optimize import minimize
from hsj_systems import *
from hsj_core import *
from hsj_opt import *

for name in ["H6", "H2O"]:
    for loc in ["mo", "boys", "lowdin"]:
        if loc == "lowdin" and name == "H2O":
            continue
        s = load(name, "sto-3g", 1.0, local=loc)
        sp = FCISpace(s["n"], s["na"], s["nb"])
        out = []
        for r in [2, 3, "full"]:
            m = JS(sp, s["h"], s["eri"], s["ec"], [("N", r)], True, False)
            rng = np.random.default_rng(5)
            best = 1e9
            for k in range(10):
                x0 = init_x(m, s, rng, cnoise=0.4)
                res = minimize(
                    m.fg,
                    x0,
                    jac=True,
                    method="L-BFGS-B",
                    options=dict(
                        maxiter=3000, maxfun=6000, ftol=1e-14, gtol=1e-8, maxcor=30
                    ),
                )
                best = min(best, res.fun)
            out.append(f"{r}:{pct(best, s):.1f}")
        print(name, loc, " ".join(out), flush=True)
