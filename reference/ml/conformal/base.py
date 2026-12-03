"""Shared loader: imports the pair-cbs model (fit.py) as a library and exposes cross-fitted predictions.

Every conformal experiment consumes `predict(train_names)` -> {mol: dict(pair level arrays + totals)}.
"""

import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PCB = os.path.join(HERE, "..", "pair-cbs")
sys.path.insert(0, PCB)
_argv = sys.argv
sys.argv = [
    "fit.py",
    "--cache",
    os.path.join(PCB, "results", "cache"),
    "--out",
    os.environ.get("CONF_SCRATCH", "/tmp/conf_scratch"),  # nosec B108 (overridable scratch)
    "--cbs",
    "tq",
]
import numpy as np
import fit as F  # noqa: E402  (pair-cbs/fit.py; module-level code only loads the cached labels)
import geoms  # noqa: E402

sys.argv = _argv

MOLS = list(geoms.GEOMS)
D = F.D
MODELS = ("ours_full", "B1_global_scale")


def predict(train_names, models=MODELS):
    """Fit on `train_names`, return per molecule valence(vv)-pair arrays and FC totals."""
    M, info = F.delta_fns(list(train_names), variants=["ours_full"])
    out = {}
    for n in MOLS:
        d = D[n]
        s = d["ptype"] == 2
        f = F.feats(d)
        rec = dict(
            e_dz=d["e_dz"][s],
            e_cbs=d["e_cbs"][s],
            diag=f["diag"][s],
            zmax=f["zmax"][s],
            P=f["P"][s],
        )
        for m in models:
            dl = M[m](n, f)[s]
            rec["delta_" + m] = dl
        out[n] = rec
    return out
