"""Molecule-level and pair-level conformal intervals, reusable for the main and the shift experiments.

Sign convention: err = prediction - truth (Eh).  Intervals are for the TRUE (CBS) valence correlation energy,
E_cbs in [Ehat - hi, Ehat - lo] (+ intersected with the one-sided bound E_cbs <= E_dz).
"""

import numpy as np
from cp_lib import cq, qreg, ALPHA

MODEL = "ours_full"


def tot(rec, model):
    pred = (rec["e_dz"] + rec["delta_" + model]).sum()
    return dict(
        Ehat=pred,
        Etrue=rec["e_cbs"].sum(),
        Edz=rec["e_dz"].sum(),
        dhat=rec["delta_" + model].sum(),
        err=pred - rec["e_cbs"].sum(),
        npair=len(rec["e_dz"]),
    )


def eps_of(train_recs, model):
    return 0.1 * np.median([abs(tot(r, model)["dhat"]) for r in train_recs])


def mol_intervals(train, cal, test, model=MODEL, alpha=ALPHA):
    """returns {method: list of (lo, hi, clipped_hi) for each test molecule}  (intervals on E_cbs, Eh)
    train/cal/test: lists of per-molecule records.  Methods: abs, norm (|dhat|+eps), rel (|E_dz|), cqr."""
    T = lambda rs: [tot(r, model) for r in rs]
    ttr, tca, tte = T(train), T(cal), T(test)
    eps = 0.1 * np.median([abs(t["dhat"]) for t in ttr])
    out = {}
    sig = dict(
        abs=lambda t: 1.0,
        norm=lambda t: abs(t["dhat"]) + eps,
        rel=lambda t: abs(t["Edz"]),
        npair=lambda t: float(t["npair"]),
    )
    for name, f in sig.items():
        q = cq([abs(t["err"]) / f(t) for t in tca], alpha)
        out[name] = [
            (t["Ehat"] - q * f(t), t["Ehat"] + q * f(t), t["Edz"]) for t in tte
        ]
    # naive (NOT conformal): Gaussian +-1.645 sigma from the in-sample training residuals
    zq = 1.6449 * np.sqrt(np.mean([t["err"] ** 2 for t in ttr]))
    out["naive"] = [(t["Ehat"] - zq, t["Ehat"] + zq, t["Edz"]) for t in tte]
    # CQR: linear quantile regression of the (in-sample) training error on |dhat|
    x = np.array([abs(t["dhat"]) for t in ttr])
    y = np.array([t["err"] for t in ttr])
    a1, b1 = qreg(x, y, alpha / 2)
    a2, b2 = qreg(x, y, 1 - alpha / 2)
    lo = lambda t: a1 + b1 * abs(t["dhat"])
    hi = lambda t: a2 + b2 * abs(t["dhat"])
    s = [max(lo(t) - t["err"], t["err"] - hi(t)) for t in tca]
    q = cq(s, alpha)
    out["cqr"] = [(t["Ehat"] - hi(t) - q, t["Ehat"] - lo(t) + q, t["Edz"]) for t in tte]
    return out, tte


def cover(iv, truth, clip=True):
    lo, hi, ub = iv
    h = min(hi, ub) if clip else hi
    return (lo <= truth <= h), (h - lo), (hi - lo), (h < hi)


# ------------------------------------------------------------------ pair level
def pair_arrays(rec, model):
    pred = rec["e_dz"] + rec["delta_" + model]
    return dict(
        pred=pred,
        true=rec["e_cbs"],
        err=pred - rec["e_cbs"],
        dhat=rec["delta_" + model],
        e_dz=rec["e_dz"],
        diag=rec["diag"],
        zmax=rec["zmax"],
    )


def pair_intervals(train, cal, test, model=MODEL, alpha=ALPHA):
    """pooled split conformal on pair scores.  Methods: abs, norm, mond_diag, mond_het.
    returns {method: list per test molecule of dict(lo, hi, covered(bool arr), width arr)}"""
    cat = lambda rs, k: np.concatenate([pair_arrays(r, model)[k] for r in rs])
    eps = 0.1 * np.median(np.abs(cat(train, "dhat")))
    err_c, dh_c = cat(cal, "err"), cat(cal, "dhat")
    dg_c, zm_c = cat(cal, "diag"), cat(cal, "zmax")
    out = {}
    classes = {
        "abs": lambda a: np.zeros(len(a["err"]), int),
        "norm": lambda a: np.zeros(len(a["err"]), int),
        "mond_diag": lambda a: a["diag"].astype(int),
        "mond_het": lambda a: (a["zmax"] >= 6.5).astype(int),
    }
    for name, cl in classes.items():
        norm = name == "norm"
        sg = (
            (lambda a: np.abs(a["dhat"]) + eps)
            if norm
            else (lambda a: np.ones(len(a["err"])))
        )
        cal_a = dict(err=err_c, dhat=dh_c, diag=dg_c, zmax=zm_c)
        sc = np.abs(err_c) / sg(cal_a)
        cc = classes[name](cal_a)
        qc = {c: cq(sc[cc == c], alpha) for c in np.unique(cc)}
        res = []
        for r in test:
            a = pair_arrays(r, model)
            c = classes[name](a)
            q = np.array([qc.get(ci, np.inf) for ci in c])
            h = q * sg(a)
            lo = a["pred"] - h
            hi = np.minimum(a["pred"] + h, a["e_dz"])  # one-sided bound: e_cbs <= e_dz
            res.append(
                dict(
                    covered=(lo <= a["true"]) & (a["true"] <= hi),
                    width=hi - lo,
                    hw=h,
                    abs_err=np.abs(a["err"]),
                    hw_sum=h.sum(),
                    hw_ssq=np.sqrt((h**2).sum()),
                    err_tot=a["err"].sum(),
                )
            )
        out[name] = res
    return out
