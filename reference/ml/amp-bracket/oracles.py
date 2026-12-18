"""Oracle checks on the cached geometries: J(exact) = RI-MP2, bracket containment, quadratic scaling.

usage: oracles.py DATADIR OUT.json
"""

import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ampbracket import mdot
from gate import lam_gershgorin, lam_lanczos
from mlamp import Geo

data = Path(sys.argv[1])
files = sorted(data.glob("*.npz"))
res = dict(
    n=0,
    max_J_minus_rimp2=0.0,
    max_E_minus_rimp2=0.0,
    max_resid=0.0,
    contain={},
    scan={},
)
rng = np.random.default_rng(1)
rows = {"dmin": [0, 0], "lanczos": [0, 0], "gersh": [0, 0]}
for f in files:
    d = np.load(f)
    if str(d["split"]) == "train" and rng.random() > 0.15:
        continue  # oracle on every held/ood geometry and a random 15% of train
    S = Geo(d)
    te = S.exact_amplitudes()
    j, r = S.jr(te)
    res["n"] += 1
    res["max_J_minus_rimp2"] = max(res["max_J_minus_rimp2"], abs(j - S.e_rimp2))
    res["max_E_minus_rimp2"] = max(
        res["max_E_minus_rimp2"], abs(mdot(S.g, te) - S.e_rimp2)
    )
    res["max_resid"] = max(res["max_resid"], float(np.abs(r).max()))
    # containment for three perturbed amplitude sets: t1, exact+noise (1%,10%)
    lam_l, lam_g = lam_lanczos(S), lam_gershgorin(S)
    p = S.pdiag()
    for name, t in [
        ("t1", S.t1()),
        ("exact+1%", te * (1 + 0.01 * rng.standard_normal(te.shape))),
        ("exact+10%", te * (1 + 0.1 * rng.standard_normal(te.shape))),
    ]:
        t = 0.5 * (t + t.transpose(1, 0, 3, 2))
        J, _, R = S.bracket(t)
        rr, rz = mdot(R, R), mdot(R, R / p)
        for key, lo in [
            ("dmin", J - rr / S.dmin),
            ("lanczos", J - rz / lam_l),
            ("gersh", J - rz / lam_g if lam_g > 0 else -np.inf),
        ]:
            ok = (lo <= S.e_rimp2 + 1e-12) and (S.e_rimp2 <= J + 1e-12)
            rows[key][0] += int(ok)
            rows[key][1] += 1
    if res["n"] <= 6 or str(d["split"]) == "ood" and res["n"] % 20 == 0:
        # quadratic scaling: t = t_exact + eps*delta
        delta = rng.standard_normal(te.shape)
        delta = 0.5 * (delta + delta.transpose(1, 0, 3, 2))
        delta *= np.abs(te).max() / np.abs(delta).max()
        eps = 10.0 ** np.arange(-4.0, -0.9, 0.5)
        errs = [S.jr(te + e * delta)[0] - S.e_rimp2 for e in eps]
        slope = np.polyfit(np.log10(eps), np.log10(errs), 1)[0]
        res["scan"][f.stem] = dict(
            slope=float(slope),
            min_err=float(min(errs)),
            all_pos=bool(min(errs) > -1e-12),
        )
res["contain"] = {k: v for k, v in rows.items()}
print(json.dumps(res, indent=1))
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
