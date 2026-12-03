"""Fit the constrained on-top pair correction + baselines; evaluate; write results/*.json.

usage: fit.py [--cache DIR] [--out results] [--cbs tq|dt]
"""

import argparse, json, os
import numpy as np
from scipy.optimize import least_squares, lsq_linear
import geoms, pairlib as pl

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="results/cache")
ap.add_argument("--out", default="results")
ap.add_argument(
    "--cbs", default="tq", help="tq: pair-level TZ/QZ X^-3 (default); dt: DZ/TZ"
)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
TYPES = {0: "cc", 1: "cv", 2: "vv"}

# ------------------------------------------------------------------ data
D = {}
for n in geoms.GEOMS:
    z = np.load(f"{args.cache}/{n}.npz")
    d = {k: z[k] for k in z.files}
    if args.cbs == "tq":
        d["e_cbs"] = pl.cbs(d["e_qz"], d["e_tz"], 4, 3)
    else:
        d["e_cbs"] = pl.cbs(d["e_tz"], d["e_dz"], 3, 2)
    d["diag"] = (d["iu_i"] == d["iu_j"]).astype(float)
    D[n] = d


def feats(d):
    """Pair-local features (no molecule-level quantities -> exact additivity)."""
    si, sj = np.sqrt(d["sig2_i"]), np.sqrt(d["sig2_j"])
    zo = orbital_Z(d)
    zi, zj = zo[d["iu_i"]], zo[d["iu_j"]]
    return dict(
        P=np.maximum(d["P_dz"], 0.0),
        e=d["e_dz"],
        eos=d["eos_dz"],
        ess=d["ess_dz"],
        dist=d["dist"],
        smax=np.maximum(si, sj),
        smin=np.minimum(si, sj),
        zmax=np.maximum(zi, zj),
        zmin=np.minimum(zi, zj),
        diag=(d["iu_i"] == d["iu_j"]).astype(float),
        ptype=d["ptype"],
    )


def stack(names, sel=None):
    out = {}
    for n in names:
        f = feats(D[n])
        f["target"] = D[n]["e_cbs"] - D[n]["e_dz"]
        f["mol"] = np.full(len(f["P"]), names.index(n))
        for k, v in f.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


# ------------------------------------------------------------------ models
ZS = {"H": 1, "Li": 3, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9}
ALLX = ["dist", "smax", "smin", "diag", "zmax", "zmin"]
MU = {k: 0.0 for k in ALLX}
SC = {k: 1.0 for k in ALLX}


def orbital_Z(d):
    """soft nearest-atom nuclear charge of each localized orbital (Gaussian-weighted over atoms,
    centroid distance in bohr). Pair-local: depends only on the orbital and its neighbours."""
    Za = np.array([ZS[x] for x in d["symbols"]], float)
    R = d["coords"] / pl.BOHR
    dA = np.linalg.norm(d["cen"][:, None] - R[None], axis=-1)
    w = np.exp(-(dA**2) / 1.0)
    w /= w.sum(1, keepdims=True)
    return (w * Za[None]).sum(1)


def X_of(f, keys):
    return (
        np.stack([(f[k] - MU[k]) / SC[k] for k in keys], 1)
        if keys
        else np.zeros((len(f["P"]), 0))
    )


class Cusp:
    """delta_ij = - c * Peff * |e_dz|^beta * exp(w . x_ij),    Peff = P * (P + P0)^(alpha - 1)

    c > 0, alpha in [0.05, 1.5], beta in [0, 1.5], P0 in [1e-5, 1e-1] (learned): Peff ~ P^alpha for
    P >> P0 (compression of the many-orders-of-magnitude range of P) but Peff ~ P * P0^(alpha-1) -- LINEAR in P --
    for P << P0, so the correction vanishes at least linearly (a bare P^alpha with the fitted alpha~0.3
    leaves 1e-6 Eh at the 1e-29 on-top density of two molecules 50 A apart: found by the size-consistency
    oracle, which is why P0 exists).  Monotone in P and |e_dz|, strictly <= 0, exactly 0 at P = 0.
    x are pair-local features (no molecule-level quantity enters), so the molecular correction is a plain
    sum over pairs: size-consistent by construction.
    use_P=False pins alpha=0 and drops P (ablation / control: no on-top information); use_e=False pins beta=0."""

    def __init__(self, keys, use_P=True, use_e=True, lam=1e-3):
        self.keys, self.use_P, self.use_e, self.lam = list(keys), use_P, use_e, lam

    def pred(self, th, f):
        c, al, be, P0 = np.exp(th[0]), th[1], th[2], np.exp(th[3])
        w = th[4:]
        P = f["P"]
        peff = P * (P + P0) ** (al - 1.0) if self.use_P else np.where(P > 0, 1.0, 0.0)
        out = (
            -c
            * peff
            * np.maximum(np.abs(f["e"]), 1e-300) ** be
            * np.exp(np.clip(X_of(f, self.keys) @ w, -8, 8))
        )
        return np.where(P > 0, out, 0.0)

    def fit(self, f):
        y = f["target"]
        ok = (y < 0) & (f["P"] > 1e-8) & (f["e"] < 0)
        P, le = f["P"][ok], np.log(-f["e"][ok])
        Xg = X_of(f, self.keys)[ok]
        wt = np.sqrt(-y[ok])
        lo = np.array(
            [
                -40,
                0.05 if self.use_P else -1e-9,
                0.0 if self.use_e else -1e-9,
                np.log(1e-5),
            ]
            + [-4] * len(self.keys)
        )
        hi = np.array(
            [40, 1.5 if self.use_P else 1e-9, 1.5 if self.use_e else 1e-9, np.log(1e-1)]
            + [4] * len(self.keys)
        )
        scale = np.abs(y).mean()
        best = None
        for lp0 in np.log([1e-4, 1e-3, 1e-2]):
            P0 = np.exp(lp0)
            L = np.log(P + P0)
            X = np.concatenate([np.ones((len(P), 1)), L[:, None], le[:, None], Xg], 1)
            off = np.log(P / (P + P0)) if self.use_P else np.zeros(len(P))
            reg = np.sqrt(self.lam) * np.eye(X.shape[1])[3:]
            A = np.concatenate([X * wt[:, None], reg])
            b = np.concatenate([(np.log(-y[ok]) - off) * wt, np.zeros(len(reg))])
            sel = [0, 1, 2] + list(range(3, X.shape[1]))
            b0 = lsq_linear(A, b, bounds=(np.delete(lo, 3), np.delete(hi, 3))).x
            th0 = np.concatenate([b0[:3], [lp0], b0[3:]])

            def res(th):
                r = (self.pred(th, f) - y) / scale
                return np.concatenate([r, np.sqrt(self.lam) * th[4:] * 0.1])

            r = least_squares(res, th0, bounds=(lo, hi), max_nfev=300)
            if best is None or r.cost < best.cost:
                best = r
        self.th = best.x
        return self

    def delta(self, f):
        return self.pred(self.th, f)


class PerType:
    """one model per pair type"""

    def __init__(self, make):
        self.make, self.m = make, {}

    def fit(self, f):
        for t in np.unique(f["ptype"]):
            s = f["ptype"] == t
            self.m[t] = self.make().fit({k: v[s] for k, v in f.items()})
        return self

    def delta(self, f):
        out = np.zeros(len(f["P"]))
        for t, m in self.m.items():
            s = f["ptype"] == t
            if s.any():
                out[s] = m.delta({k: v[s] for k, v in f.items()})
        return out


class ScaleE:
    """baseline: delta = s_type * e_dz   (types: 'none' one global s; 'type' per pair type;
    'ostype' per type separate OS and SS scaling)"""

    def __init__(self, mode):
        self.mode, self.s = mode, {}

    def cols(self, f):
        if self.mode == "ostype":
            return [(t, c) for t in (0, 1, 2) for c in ("eos", "ess")]
        if self.mode == "type":
            return [(t, "e") for t in (0, 1, 2)]
        return [(None, "e")]

    def fit(self, f):
        for t, c in self.cols(f):
            s = np.ones(len(f["e"]), bool) if t is None else f["ptype"] == t
            if s.sum() == 0:
                continue
        # joint lstsq, one coefficient per (type,col)
        A = np.stack([self._col(f, t, c) for t, c in self.cols(f)], 1)
        ok = np.abs(A).sum(0) > 0
        coef = np.zeros(A.shape[1])
        coef[ok] = np.linalg.lstsq(A[:, ok], f["target"], rcond=None)[0]
        self.coef = coef
        return self

    def _col(self, f, t, c):
        v = f[c].copy()
        if t is not None:
            v = np.where(f["ptype"] == t, v, 0.0)
        return v

    def delta(self, f):
        A = np.stack([self._col(f, t, c) for t, c in self.cols(f)], 1)
        return A @ self.coef


def mult(f):
    """ordered-pair multiplicity: the TOTAL on-top pair density sums ordered (i,j)."""
    return np.where(f["diag"] > 0, 1.0, 2.0)


class Global:
    """DBBSC-like global on-top functional prototype.  The correction is a function of the
    TOTAL (molecule-integrated) on-top pair density only:  Delta = -c * (sum_ij P_ij)^alpha...
    no pair resolution, no pair type, no e_dz.  Fitted on molecule totals."""

    def fit_mols(self, fs):
        # fs: list of per-molecule feature dicts with 'target' (pair-level); fit on molecule sums
        tot = np.array([f["target"][f["ptype"] == 2].sum() for f in fs])
        Ptot = np.array(
            [np.sum(mult(f)[f["ptype"] == 2] * f["P"][f["ptype"] == 2]) for f in fs]
        )
        self.c = float(-(Ptot @ tot) / (Ptot @ Ptot))  # delta = -c * Ptot  (positive c)
        return self

    def delta_mol(self, f):
        return -self.c * np.sum(mult(f)[f["ptype"] == 2] * f["P"][f["ptype"] == 2])


# ------------------------------------------------------------------ evaluation
def mol_totals(names, delta_fn, fc=True):
    """returns per molecule dict: E_dz, E_cbs, E_corr (model).  fc: valence-valence pairs only"""
    out = {}
    for n in names:
        d = D[n]
        s = d["ptype"] == 2 if fc else np.ones(len(d["e_dz"]), bool)
        f = feats(d)
        dl = delta_fn(n, f)
        out[n] = dict(
            dz=d["e_dz"][s].sum(),
            cbs=d["e_cbs"][s].sum(),
            model=(d["e_dz"] + dl)[s].sum(),
            tz=d["e_tz"][s].sum(),
            qz=d["e_qz"][s].sum(),
        )
    return out


def rxn_energy(tot, stoich, key):
    return sum(c * tot[s][key] for s, c in stoich.items())


def evaluate(models, names, fc=True):
    """models: dict name->delta_fn(n,f).  returns per-molecule and per-reaction tables."""
    res = {"mols": {}, "rxn": {}}
    tots = {m: mol_totals(sorted(geoms.GEOMS), fn, fc) for m, fn in models.items()}
    for m, T in tots.items():
        err, inc = [], []
        for n in names:
            e = T[n]["model"] - T[n]["cbs"]
            res["mols"].setdefault(n, {})[m] = float(e)
            err.append(abs(e))
            inc.append(abs(T[n]["cbs"] - T[n]["dz"]))
        res["mols"].setdefault("_summary", {})[m] = dict(
            mae_mEh=1e3 * float(np.mean(err)),
            pct_of_increment=100 * float(np.sum(err) / np.sum(inc)),
            mean_pct_of_increment=100 * float(np.mean(np.array(err) / np.array(inc))),
        )
    raw = {n: tots["raw"][n] for n in tots["raw"]} if "raw" in tots else None
    for rn, st in geoms.REACTIONS:
        ref = rxn_energy(tots["raw"], st, "cbs")
        res["rxn"][rn] = {
            "cbs_mEh": 1e3 * ref,
            "dz_mEh": 1e3 * rxn_energy(tots["raw"], st, "dz"),
        }
        for m, T in tots.items():
            res["rxn"][rn][m] = 1e3 * (rxn_energy(T, st, "model") - ref)
    return res, tots


def summarize_rxn(res, models, subset=None):
    rows = {}
    for m in models:
        e = [abs(v[m]) for k, v in res["rxn"].items() if subset is None or k in subset]
        rows[m] = float(np.mean(e))
    return rows


FULL = ["smax", "smin", "diag", "zmax", "zmin"]
VARIANTS = {  # name -> (keys, use_P, use_e)
    "ours_full": (
        FULL,
        True,
        True,
    ),  # on-top P + e_DZ + orbital size/charge/diag features
    "ours_cusp_only": (FULL, True, False),  # no e_DZ in the form
    "ours_noZ": (["smax", "smin", "diag"], True, True),
    "ours_noP": (FULL, False, True),  # CONTROL: same form, on-top information removed
    "ours_P_only": ([], True, False),  # P^alpha only (per pair type)
    "ours_full_dist": (FULL + ["dist"], True, True),
}
HEADLINE = "ours_full"


def make(name, lam=1e-3):
    keys, up, ue = VARIANTS[name]
    return PerType(lambda: Cusp(keys, up, ue, lam))


def fit_baselines(names):
    """returns (delta_fn dict, parameters) fit on molecules `names`."""
    ft = stack(names)
    B = {k: ScaleE(k).fit(ft) for k in ("type", "ostype")}
    glob = Global().fit_mols(
        [{k: v[ft["mol"] == i] for k, v in ft.items()} for i in range(len(names))]
    )
    fc = [
        (
            D[n]["e_dz"][D[n]["ptype"] == 2].sum(),
            D[n]["e_cbs"][D[n]["ptype"] == 2].sum(),
        )
        for n in names
    ]
    s_fc = float(sum(e * (c - e) for e, c in fc) / sum(e * e for e, c in fc))
    ae = [(D[n]["e_dz"].sum(), D[n]["e_cbs"].sum()) for n in names]
    s_ae = float(sum(e * (c - e) for e, c in ae) / sum(e * e for e, c in ae))
    return B, glob, s_fc, s_ae


def delta_fns(names, variants=tuple(VARIANTS), lam=1e-3):
    ft = stack(names)
    for k in ALLX:
        v = ft[k][ft["ptype"] == 2]
        MU[k], SC[k] = float(v.mean()), float(v.std() + 1e-12)
    mods = {v: make(v, lam).fit(ft) for v in variants}
    B, glob, s_fc, s_ae = fit_baselines(names)
    M = {
        "raw": lambda n, f: np.zeros(len(f["P"])),
        "B1_global_scale": lambda n, f: np.where(
            f["ptype"] == 2, s_fc * f["e"], s_ae * f["e"]
        ),
        "B2_type_scale": lambda n, f: B["type"].delta(f),
        "B2b_type_os_ss_scale": lambda n, f: B["ostype"].delta(f),
        "B3_global_ontop": lambda n, f: np.where(
            f["ptype"] == 2, -glob.c * mult(f) * f["P"], 0.0
        ),
    }
    for v in variants:
        M[v] = (lambda m: lambda n, f: m.delta(f))(mods[v])
    return M, dict(mods=mods, B=B, glob=glob, s_fc=s_fc, s_ae=s_ae)


def lomo(names_pool, which, lam=1e-3):
    """leave-one-molecule-out over `names_pool`: returns {mol: delta array} for each model in `which`."""
    out = {w: {} for w in which}
    for n in names_pool:
        rest = [m for m in names_pool if m != n]
        M, _ = delta_fns(rest, variants=[w for w in which if w in VARIANTS], lam=lam)
        f = feats(D[n])
        for w in which:
            out[w][n] = M[w](n, f)
    return out


def summarize_lomo(pred, names):
    """per-model: molecule MAE / pooled % of increment (FC) and reaction MAE over reactions whose
    species are all in `names`."""
    res = {}
    for w, P in pred.items():
        e, inc = [], []
        tot = {}
        for n in names:
            d = D[n]
            s = d["ptype"] == 2
            m = (d["e_dz"] + P[n])[s].sum()
            tot[n] = (d["e_dz"][s].sum(), d["e_cbs"][s].sum(), m)
            e.append(m - tot[n][1])
            inc.append(tot[n][1] - tot[n][0])
        rx = []
        for rn, st in geoms.REACTIONS:
            if all(x in tot for x in st):
                ref = sum(c * tot[x][1] for x, c in st.items())
                rx.append(
                    (
                        rn,
                        1e3 * (sum(c * tot[x][2] for x, c in st.items()) - ref),
                        1e3 * (sum(c * tot[x][0] for x, c in st.items()) - ref),
                    )
                )
        res[w] = dict(
            mae_mEh=1e3 * float(np.mean(np.abs(e))),
            pct_of_increment=100 * float(np.sum(np.abs(e)) / np.sum(np.abs(inc))),
            per_mol_mEh={n: 1e3 * float(x) for n, x in zip(names, e)},
            rxn_mae_mEh=float(np.mean([abs(r[1]) for r in rx])) if rx else None,
            rxn_raw_mae_mEh=float(np.mean([abs(r[2]) for r in rx])) if rx else None,
            rxn={r[0]: r[1] for r in rx},
        )
    return res


def main(lomo_runs=True):
    train, test = geoms.TRAIN, geoms.TEST
    M, info = delta_fns(train)
    outj = {
        "cbs_level": args.cbs,
        "s_global_fc": info["s_fc"],
        "s_global_ae": info["s_ae"],
        "B3_c": info["glob"].c,
        "feature_norm": {k: [MU[k], SC[k]] for k in ALLX},
        "params": {},
    }
    for v, m in info["mods"].items():
        outj["params"][v] = {
            TYPES[t]: dict(
                zip(
                    ["logc", "alpha", "beta", "logP0"] + m.m[t].keys,
                    map(float, m.m[t].th),
                )
            )
            for t in m.m
        }
    outj["params"]["scale_type_coef"] = info["B"]["type"].coef.tolist()
    outj["params"]["scale_ostype_coef"] = info["B"]["ostype"].coef.tolist()
    for fc in (True, False):
        lab = "FC" if fc else "AE"
        res_te, tots = evaluate(M, test, fc)
        res_tr, _ = evaluate(M, train, fc)
        outj[f"test_{lab}"], outj[f"train_{lab}"] = res_te, res_tr
        outj[f"tot_{lab}"] = {
            m: {n: {kk: float(vv) for kk, vv in T[n].items()} for n in T}
            for m, T in tots.items()
        }
    if lomo_runs:
        which = ["B1_global_scale", "B2_type_scale", "B3_global_ontop"] + list(VARIANTS)
        outj["lomo_train_FC"] = summarize_lomo(lomo(train, which), train)
        outj["lomo_all_FC"] = summarize_lomo(
            lomo(list(geoms.GEOMS), which), list(geoms.GEOMS)
        )
    outj["oracle_pairsum_max_abs"] = float(
        max(max(abs(D[n][f"sum_err_{b}"]) for b in ("dz", "tz", "qz")) for n in D)
    )
    outj["min_match"] = float(
        min(D[n][f"match_{b}"].min() for n in D for b in ("dz", "tz", "qz"))
    )
    bias = []
    for n in D:
        s = (D[n]["ptype"] == 2) & (D[n]["P_qz"] > 1e-3)
        bias += list(D[n]["P_dz"][s] / D[n]["P_qz"][s])
    outj["P_dz_over_P_qz_vv"] = dict(
        mean=float(np.mean(bias)), min=float(np.min(bias)), max=float(np.max(bias))
    )
    if lomo_runs:  # the oracle script calls main(lomo_runs=False) and must not overwrite the full result
        json.dump(outj, open(f"{args.out}/fit_{args.cbs}.json", "w"), indent=1)
    return outj, M, info["mods"], info["glob"], D


def fmt(x):
    return "n/a" if x is None else f"{x:.2f}"


def report(o):
    for lab in ("FC", "AE"):
        print(f"=== TEST {lab}: total-corr-energy error (8 held-out molecules) ===")
        for m, v in o[f"test_{lab}"]["mols"]["_summary"].items():
            print(
                f"  {m:24s} MAE {v['mae_mEh']:8.3f} mEh   pooled {v['pct_of_increment']:7.2f}% of CBS increment remaining"
            )
    rx = o["test_FC"]["rxn"]
    ms = [m for m in next(iter(rx.values())) if m not in ("cbs_mEh", "dz_mEh")]
    print("=== TEST reactions (FC), error vs CBS in mEh; mean |err| last ===")
    for rn, v in rx.items():
        print(
            f"{rn:30s} cbs {v['cbs_mEh']:8.3f} "
            + " ".join(f"{m[:11]}={v[m]:7.2f}" for m in ms)
        )
    print(
        "MAE: "
        + " ".join(
            f"{m[:11]}={np.mean([abs(v[m]) for v in rx.values()]):.2f}" for m in ms
        )
    )
    for key in ("lomo_train_FC", "lomo_all_FC"):
        if key in o:
            print("===", key)
            for m, v in o[key].items():
                print(
                    f"  {m:20s} mol MAE {v['mae_mEh']:7.2f} mEh  {v['pct_of_increment']:6.2f}%   rxn MAE {fmt(v['rxn_mae_mEh'])} (raw {fmt(v['rxn_raw_mae_mEh'])}, n={len(v['rxn'])})"
                )


if __name__ == "__main__":
    report(main()[0])
