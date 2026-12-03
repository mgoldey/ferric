"""Stage 1: every model fit the conformal analysis needs, cached to results/fits_*.pkl.

Each fit re-trains the pair-cbs model (ours_full + global-scale baseline) on a subset of molecules and
stores the vv-pair predictions for ALL 31 molecules (analysis decides which are train/cal/test).
usage: python run_fits.py [main|shift|jack]   (default all)
"""

import os, sys, pickle, itertools
import numpy as np
from multiprocessing import Pool
import base

OUT = os.path.join(base.HERE, "results")
os.makedirs(OUT, exist_ok=True)
MOLS = base.MOLS
R_MAIN, R_SHIFT = 500, 300
N_TR, N_CAL = (
    14,
    9,
)  # n_cal = 9 gives exactly 90% finite-sample coverage: ceil(10*0.9)/10

SHIFT = {
    "element": [
        "LiH",
        "LiF",
        "BH3",
        "HF",
        "F2",
        "CH3F",
    ],  # contain Li / B / F (never in the source's bulk)
    "size": [
        "CO2",
        "N2O",
        "HCOOH",
        "CH3CN",
        "CH2CO",
        "C3H6",
        "CH3OCH3",
    ],  # >=36 valence pairs
    "unsat": [
        "N2",
        "CO",
        "HCN",
        "HNC",
        "C2H2",
        "CO2",
        "N2O",
        "C2H4",
        "H2CO",
        "HNO",
        "CH3CN",
        "CH2NH",
        "CH2CO",
    ],
}


def work(train):
    return base.predict(train)


def main(which):
    rng = np.random.default_rng(20261203)
    if which in ("main", "all"):
        splits = []
        for r in range(R_MAIN):
            p = [MOLS[i] for i in rng.permutation(len(MOLS))]
            splits.append(
                dict(train=p[:N_TR], cal=p[N_TR : N_TR + N_CAL], test=p[N_TR + N_CAL :])
            )
        with Pool(2) as pool:
            preds = pool.map(work, [s["train"] for s in splits], chunksize=8)
        for s, p in zip(splits, preds):
            s["pred"] = p
        pickle.dump(splits, open(f"{OUT}/fits_main.pkl", "wb"))
        print("main done", flush=True)
    if which in ("shift", "all"):
        res = {}
        for name, T in SHIFT.items():
            S = [m for m in MOLS if m not in T]
            ntr = min(12, len(S) - N_CAL)
            splits = []
            for r in range(R_SHIFT):
                p = [S[i] for i in rng.permutation(len(S))]
                splits.append(
                    dict(
                        train=p[:ntr],
                        cal=p[ntr : ntr + N_CAL],
                        idtest=p[ntr + N_CAL :],
                        shifted=T,
                    )
                )
            with Pool(2) as pool:
                preds = pool.map(work, [s["train"] for s in splits], chunksize=8)
            for s, p in zip(splits, preds):
                s["pred"] = p
            res[name] = splits
            print("shift", name, "done", ntr, len(S), flush=True)
        pickle.dump(res, open(f"{OUT}/fits_shift.pkl", "wb"))
    if which in ("jack", "all"):
        jobs = {(m,): [x for x in MOLS if x != m] for m in MOLS}
        for a, b in itertools.combinations(MOLS, 2):
            jobs[(a, b)] = [x for x in MOLS if x not in (a, b)]
        keys = list(jobs)
        with Pool(2) as pool:
            preds = pool.map(work, [jobs[k] for k in keys], chunksize=8)
        pickle.dump(dict(zip(keys, preds)), open(f"{OUT}/fits_jack.pkl", "wb"))
        print("jack done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
