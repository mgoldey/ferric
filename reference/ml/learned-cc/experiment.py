"""Main experiment: baselines, global fit, functional fit, held-out evaluation, LOMO CV.
Run: cd reference/ml/learned-cc && OPENBLAS_NUM_THREADS=1 python experiment.py
Needs the FCI cache (dataset.load computes it on first use; slow for N2/C2/H8).
"""

import json, os, sys, time
import numpy as np
import family as F, dataset
from run_fit import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)


def method_table(points, beta_g, gam, s0, extra_methods=None):
    def cold(beta, g=None, s=0.1):
        def fn(p):
            o = p.run(beta, g, s, warm=False, maxit=200)
            return (o["e"], True) if o["converged"] else (np.nan, False)

        return fn

    def ccsd(p):
        e, et, c = p.ccsd_t()
        return (e, c)

    def ccsd_t(p):
        e, et, c = p.ccsd_t()
        return (e + et, c)

    m = {"CCSD": ccsd, "CCSD(T)": ccsd_t, "DCSD": cold(F.BETA_DCSD)}
    if beta_g is not None:
        m["global"] = cold(beta_g)
    if gam is not None:
        m["functional"] = cold(gam[0], gam[1], s0)
    return m


def main():
    t0 = time.time()
    train = load_points("train")
    test = load_points("test")
    print(
        f"{len(train)} train, {len(test)} test points; load {time.time() - t0:.0f}s",
        flush=True,
    )
    res = {}
    # ---- global fit on all train
    bg = fit(train, F.BETA_DCSD.copy(), "global")
    res["beta_global"] = bg.tolist()
    # ---- functional: choose s0 and lam by leave-one-molecule-out CV on TRAIN only
    mols = sorted({p.name for p in train})
    best = None
    cv = {}
    for s0 in (0.05, 0.2):
        for lam in (3.0,):
            err = []
            for m in mols:
                tr = [p for p in train if p.name != m]
                va = [p for p in train if p.name == m]
                x = fit(
                    tr,
                    np.concatenate([bg, np.zeros(3)]),
                    "func",
                    s0=s0,
                    lam=lam,
                    verbose=False,
                )
                r = residuals_for(va, x[:3], x[3:], s0, "both")
                err.append(np.mean(np.abs(r)))
            cv[f"{s0}/{lam}"] = float(np.mean(err))
            print(
                f"  LOMO-CV functional s0={s0} lam={lam}: MAE {cv[f'{s0}/{lam}']:.3f}",
                flush=True,
            )
            if best is None or cv[f"{s0}/{lam}"] < best[0]:
                best = (cv[f"{s0}/{lam}"], s0, lam)
    res["cv_functional"] = cv
    _, s0, lam = best
    x = fit(train, np.concatenate([bg, np.zeros(3)]), "func", s0=s0, lam=lam)
    res.update(beta_func=x[:3].tolist(), gamma_func=x[3:].tolist(), s0=s0, lam=lam)
    methods = method_table(train + test, bg, (x[:3], x[3:]), s0)
    rows = table(train + test, methods)
    res["rows"] = rows
    for grp, label in (("train", "TRAIN"), ("test", "TEST (held out)")):
        summarize([r for r in rows if r["group"] == grp], methods, label)
    res["npe"] = npe(rows, methods)
    # ---- leave-one-molecule-out: fits that NEVER saw the molecule, evaluated on its whole curve
    allp = train + test
    res["lomo"] = {}
    for m in ("H2O", "N2"):
        tr = [p for p in train if p.name != m]
        curve = [p for p in allp if p.name == m]
        b_m = fit(tr, F.BETA_DCSD.copy(), "global", verbose=False)
        x_m = fit(
            tr,
            np.concatenate([b_m, np.zeros(3)]),
            "func",
            s0=s0,
            lam=lam,
            verbose=False,
        )
        meths = method_table(curve, b_m, (x_m[:3], x_m[3:]), s0)
        rr = table(curve, meths)
        res["lomo"][m] = dict(
            beta=b_m.tolist(), x=x_m.tolist(), rows=rr, npe=npe(rr, meths)[m]
        )
        print(f"--- LOMO {m}: beta {np.round(b_m, 3)} func {np.round(x_m, 3)}")
        summarize(rr, meths, f"{m} curve, fit WITHOUT {m}")
        print(
            "    NPE (mEh):",
            {
                k: (None if v is None else round(v, 3))
                for k, v in res["lomo"][m]["npe"].items()
            },
        )
    json.dump(res, open(os.path.join(OUT, "main.json"), "w"), indent=1)
    print("saved; total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
