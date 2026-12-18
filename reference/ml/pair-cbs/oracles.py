"""Oracles: (1) size consistency at 50 A (corrected = sum of monomers), (2) correction -> 0 as P -> 0,
(3) localized pair sum == canonical MP2 (reads the cached labels + recomputes dimer).
usage: oracles.py [--cbs tq]"""

import sys, json
import numpy as np
import ferric

sys.argv = [sys.argv[0]] + sys.argv[1:]
import fit, geoms, pairlib as pl

o, M, mods, glob, D = fit.main(lomo_runs=False)
MODELS = ["ours_full", "ours_cusp_only", "ours_noP"]


import os

NRAD, NLEB = int(os.environ.get("NRAD", 75)), int(os.environ.get("NLEB", 29))


def run(symbols, coords):
    mol = ferric.Molecule.from_arrays(symbols, coords)
    r = pl.analyze(
        mol,
        mol.atomic_numbers(),
        np.array(mol.coords_bohr()),
        bases=("cc-pvdz",),
        nrad=NRAD,
        nleb=NLEB,
    )
    r["symbols"], r["coords"] = np.array(symbols), np.asarray(coords, float)
    return r


def corrected(r, model):
    f = fit.feats(r)
    return r["e_dz"], model(None, f), f, r["ptype"]


sA, pA = geoms.get("H2O")
sB, pB = geoms.get("CH4")
pB2 = pB + np.array([50.0, 0, 0])
dim = run(sA + sB, np.vstack([pA, pB2]))
mA, mB = run(sA, pA), run(sB, pB)
out = {}
for mn in MODELS:
    model = M[mn]
    tot = {}
    for lab, r in (("dimer", dim), ("A", mA), ("B", mB)):
        e, dl, f, pt = corrected(r, model)
        tot[lab] = dict(
            raw=float(e.sum()),
            corr=float((e + dl).sum()),
            delta=float(dl.sum()),
            raw_vv=float(e[pt == 2].sum()),
            corr_vv=float((e + dl)[pt == 2].sum()),
        )
    res = {k: tot["dimer"][k] - tot["A"][k] - tot["B"][k] for k in tot["dimer"]}
    # inter-fragment pairs: those whose centers are > 25 A apart
    cen = dim["cen"]
    i, j = dim["iu_i"], dim["iu_j"]
    far = np.linalg.norm(cen[i] - cen[j], axis=1) > 25 * 1.8897
    e, dl, f, pt = corrected(dim, model)
    res["n_inter_pairs"] = int(far.sum())
    res["max_abs_P_inter"] = float(np.abs(f["P"][far]).max())
    res["max_abs_delta_inter"] = float(np.abs(dl[far]).max())
    res["max_abs_e_inter"] = float(np.abs(e[far]).max())
    out[mn] = dict(totals=tot, dimer_minus_monomers=res)
    print(mn, {k: f"{v:.3e}" for k, v in res.items()})
# pair-sum oracle on the dimer + cache
out["pairsum_err_dimer"] = float(dim["sum_err_dz"])
out["pairsum_err_cache_max"] = o["oracle_pairsum_max_abs"]
# P -> 0 limit of the fitted forms (analytic evaluation)
for mn in MODELS:
    f = dict(
        P=np.array([1e-3, 1e-6, 1e-12, 1e-30, 0.0]),
        e=np.full(5, -1e-3),
        eos=np.zeros(5),
        ess=np.zeros(5),
        dist=np.full(5, 5.0),
        smax=np.full(5, 1.4),
        smin=np.full(5, 1.3),
        zmax=np.full(5, 8.0),
        zmin=np.full(5, 6.0),
        diag=np.zeros(5),
        ptype=np.full(5, 2),
    )
    out[mn]["delta_vs_P"] = {str(p): float(d) for p, d in zip(f["P"], M[mn](None, f))}
    print(mn, "delta(P) at e=-1e-3:", out[mn]["delta_vs_P"])
out["grid"] = [NRAD, NLEB]
json.dump(out, open(f"results/oracles_grid{NRAD}x{NLEB}.json", "w"), indent=1)
