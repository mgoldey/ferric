"""Train the pair-local ridge models and evaluate J readout, brackets and the PCG gate.

usage: run_eval.py DATADIR OUT.json
"""

import json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ampbracket import fop, mdot
from gate import UEH, lam_gershgorin, lam_lanczos, pcg
from mlamp import Geo, accumulate, features, predict, prep, solve

data, outp = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted(data.glob("*.npz"))
NBS = (1, 2, 3)
LAMS = (1e-8, 1e-6, 1e-4, 1e-2)
TOLS = (100e-6, 20e-6, 10e-6)

by = defaultdict(list)
for f in files:
    by[str(np.load(f)["split"])].append(f)
print({k: len(v) for k, v in by.items()}, flush=True)

# ---- training: normal equations, validation = last 20 train seeds of each molecule
val_ids = {f for f in by["train"] if int(f.stem.split("_")[-1]) >= 180}
nf = features(np.zeros((1, 1, 9))).shape[-1]
acc = {
    nb: dict(
        fit=[np.zeros((nb * nf, nb * nf)), np.zeros(nb * nf)],
        val=[np.zeros((nb * nf, nb * nf)), np.zeros(nb * nf)],
    )
    for nb in NBS
}
valgeos = []
t0 = time.time()
for n, f in enumerate(by["train"]):
    G = Geo(np.load(f))
    which = "val" if f in val_ids else "fit"
    for nb in NBS:
        accumulate(G, nb, *acc[nb][which])
    if f in val_ids:
        valgeos.append(G)
    if n % 100 == 0:
        print("acc", n, f"{time.time() - t0:.0f}s", flush=True)


def val_err(nb, th, geos):
    e = []
    for G in geos:
        e.append(abs(G.jr(predict(G, nb, th))[0] - G.e_rimp2))
    return float(np.mean(e))


theta, chosen = {}, {}
for nb in NBS:
    A, b = acc[nb]["fit"]
    best = min(((val_err(nb, solve(A, b, l), valgeos), l) for l in LAMS))
    chosen[nb] = dict(lam=best[1], val_mean_abs_err_uEh=best[0] * UEH)
    A2 = A + acc[nb]["val"][0]
    b2 = b + acc[nb]["val"][1]
    theta[nb] = solve(A2, b2, best[1])
    print("nb", nb, chosen[nb], flush=True)
del valgeos


# ---- evaluation
def row_for(S, t, lam_l, lam_g, te):
    J, _, R = S.bracket(t)
    p = S.pdiag()
    rr, rz = mdot(R, R), mdot(R, R / p)
    return dict(
        err=(J - S.e_rimp2) * UEH,
        w_dmin=rr / S.dmin * UEH,
        w_lanczos=rz / lam_l * UEH,
        w_gersh=(rz / lam_g * UEH if lam_g > 0 else None),
        relamp=float(np.sqrt(mdot(t - te, t - te) / mdot(te, te))),
    )


results = []
for split in ("held", "ood"):
    for f in by[split]:
        S = Geo(np.load(f))
        lam_l, lam_g = lam_lanczos(S), lam_gershgorin(S)
        te = S.exact_amplitudes()
        starts = {"t1": S.t1()}
        b = S.jacobi_basis(3)
        starts["jacobi1"] = b[0] + b[1]
        starts["jacobi2"] = b[0] + b[1] + b[2]
        for nb in NBS:
            starts[f"ml{nb}"] = predict(S, nb, theta[nb])
        rec = dict(
            mol=S.mol,
            split=split,
            file=f.stem,
            e_rimp2=S.e_rimp2,
            no=S.no,
            nv=S.nv,
            lam_lanczos=lam_l,
            lam_gersh=lam_g,
            dmin=S.dmin,
            starts={},
            gate={},
        )
        for name, t in starts.items():
            rec["starts"][name] = row_for(S, t, lam_l, lam_g, te)
            rows = pcg(S, t, 40, S.e_rimp2, lam_p=lam_l)
            g = {}
            for tol in TOLS:
                tag = f"{int(tol * UEH)}"
                g["w_dmin" + tag] = next(
                    (r["k"] for r in rows if (r["J"] - r["L_dmin"]) <= tol), None
                )
                g["w_P" + tag] = next(
                    (r["k"] for r in rows if (r["J"] - r["L_P"]) <= tol), None
                )
                g["true" + tag] = next(
                    (r["k"] for r in rows if abs(r["err"]) <= tol), None
                )
            rec["gate"][name] = g
        results.append(rec)
        print(
            split,
            f.stem,
            {k: round(v["err"], 1) for k, v in rec["starts"].items()},
            flush=True,
        )
outp.write_text(json.dumps(dict(chosen=chosen, results=results), indent=1))
