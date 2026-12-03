"""Run every baseline and the learned pole-removal resummation; write results/*.json and tables."""

import sys, os, json, warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import least_squares
import dataset as D
import resum as R

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
MH = 1e3  # Eh -> mEh

HELD = {
    "H2O",
    "N2",
    "HF",
    "BH3",
    "H6",
    "LiH",
    "C2",
    "CH4",
    "BeH2",
}  # fixed before any model was fitted
MIN_OVERLAP = 0.3  # |<HF|FCI>| below this: FCI is not the HF state's
KAPPA_DEFAULT = 1.1


def load_points():
    pts, dropped = [], []
    for lab, f in D.all_points():
        try:
            d = D.load(lab, f, verbose=False)
        except Exception as ex:
            dropped.append((lab, f, "no data: " + repr(ex)[:60]))
            continue
        if not d["scf_ok"]:
            dropped.append((lab, f, "RHF not converged"))
            continue
        if d["fci_overlap0"] < MIN_OVERLAP:
            dropped.append((lab, f, f"overlap {d['fci_overlap0']:.3f}"))
            continue
        a = D.load_aux(lab, f)
        E = np.asarray(d["E"], float)
        gap = float(a["lumo"] - a["homo"])
        sing = R.dominant_singularity(E)
        p = dict(
            label=lab,
            f=f,
            mol=D.molecule_of(lab),
            name=f"{lab} x{f:g}",
            E=E,
            fci=float(d["fci_corr"]),
            gap=gap,
            t2max=float(d["t2max"]),
            t2norm=float(d["t2norm"]),
            nocc=int(d["nocc"]),
            ovl=float(d["fci_overlap0"]),
            num=a["num"],
            den=a["den"],
            sing=sing,
            stretched=f > 1.0 + 1e-9,
            ndet=int(d["ndet"]),
        )
        pts.append(p)
    return pts, dropped


def features(p, level):
    E = p["E"]
    x = [E[3] / E[2], np.log(p["gap"]), p["t2max"], p["t2norm"] / np.sqrt(p["nocc"])]
    if level == 4:
        x.append(E[4] / E[3])
    return np.array(x)


def resum_pole(p, z, level):
    rho = 1.0 - np.exp(z)  # pole at 1/rho; z=0 -> rho=0 (plain truncation)
    return R.pole_factor(p["E"], rho, level)


class PoleModel:
    """z = th . standardised(features); rho = 1 - exp(z); energy = pole_factor(E, rho)."""

    def __init__(self, level, ridge=0.3, feats=None):
        self.level, self.ridge, self.feats = level, ridge, feats

    def _X(self, pts):
        X = np.array([features(p, self.level) for p in pts])
        return X if self.feats is None else X[:, self.feats]

    def fit(self, pts):
        X = self._X(pts)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Xs = (X - self.mu) / self.sd
        fci = np.array([p["fci"] for p in pts])
        k = Xs.shape[1]
        wgt = 1.0 / np.sqrt(
            np.abs(fci)
        )  # error^2/|Ecorr|: between absolute and relative loss

        def res(th):
            z = th[0] + Xs @ th[1:]
            z = np.clip(z, -4, 4)
            pred = np.array([resum_pole(p, zi, self.level) for p, zi in zip(pts, z)])
            return np.concatenate(
                [(pred - fci) * wgt * 10, np.sqrt(self.ridge) * th[1:]]
            )

        best = None
        for th0 in (np.zeros(k + 1), np.r_[0.4, np.zeros(k)], np.r_[-0.4, np.zeros(k)]):
            r = least_squares(res, th0, loss="soft_l1", f_scale=0.5)
            if best is None or r.cost < best.cost:
                best = r
        self.th = best.x
        return self

    def z(self, pts):
        Xs = (self._X(pts) - self.mu) / self.sd
        return np.clip(self.th[0] + Xs @ self.th[1:], -4, 4)

    def predict(self, pts):
        return np.array(
            [resum_pole(p, zi, self.level) for p, zi in zip(pts, self.z(pts))]
        )


class SingularityModel:
    """Stage 1: ridge regression of the series-derived Re(1/s) (log-transformed modulus not needed: Re(1/s) is
    what a one-pole removal uses).  Stage 2: pole_factor with the predicted rho."""

    def __init__(self, level, ridge=1.0):
        self.level, self.ridge = level, ridge

    @staticmethod
    def target(p):
        s = p["sing"]["pole"]
        return np.nan if s is None else float(np.real(1.0 / s))

    def fit(self, pts):
        pts = [p for p in pts if np.isfinite(self.target(p))]
        X = np.array([features(p, self.level) for p in pts])
        y = np.array([self.target(p) for p in pts])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Xs = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        A = Xs.T @ Xs + self.ridge * np.diag([0] + [1] * (Xs.shape[1] - 1))
        self.w = np.linalg.solve(A, Xs.T @ y)
        return self

    def rho(self, pts):
        X = np.array([features(p, self.level) for p in pts])
        return np.c_[np.ones(len(X)), (X - self.mu) / self.sd] @ self.w

    def predict(self, pts):
        return np.array(
            [
                R.pole_factor(p["E"], min(r, 0.98), self.level)
                for p, r in zip(pts, self.rho(pts))
            ]
        )


class ScaledMP2:
    """E ~ c * E2 with one global c (the cheapest 'learned' competitor)."""

    def fit(self, pts):
        w = np.array([1 / np.sqrt(abs(p["fci"])) for p in pts])
        a = np.array([p["E"][2] for p in pts]) * w
        b = np.array([p["fci"] for p in pts]) * w
        self.c = float(a @ b / (a @ a))
        return self

    def predict(self, pts):
        return np.array([self.c * p["E"][2] for p in pts])


def fit_kappa(pts):
    ks = np.linspace(0.3, 6, 58)
    err = [
        np.mean(
            [
                abs(R.kappa_mp2(p["num"], p["den"], k) - p["fci"])
                / np.sqrt(abs(p["fci"]))
                for p in pts
            ]
        )
        for k in ks
    ]
    return float(ks[int(np.argmin(err))])


def rho_oracle(p, level):
    """The one rho that makes the pole-removed MP-level resummation exact (what the model is trying to predict)."""
    f = lambda r: R.pole_factor(p["E"], r, level) - p["fci"]
    from scipy.optimize import brentq

    grid = np.linspace(-4, 0.995, 400)
    v = np.array([f(r) for r in grid])
    idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    if len(idx) == 0:
        return np.nan
    j = idx[np.argmin(np.abs(grid[idx]))]
    return float(brentq(f, grid[j], grid[j + 1]))


def baselines(p, kappa_fit):
    E = p["E"]
    out = {
        "MP2": R.mp(E, 2),
        "MP2.5": R.mp25(E),
        "MP3": R.mp(E, 3),
        "Pade[0/1](E2,E3)": R.geo(E),
        f"kMP2(k={KAPPA_DEFAULT})": R.kappa_mp2(p["num"], p["den"], KAPPA_DEFAULT),
        f"kMP2(k={kappa_fit:.2f} fit)": R.kappa_mp2(p["num"], p["den"], kappa_fit),
        "MP4": R.mp(E, 4),
        "Pade[1/1](E2-E4)": R.pade11(E),
    }
    qa, cplx = R.quad_corr(E)
    out["QuadApprox(E0-E4)"] = qa
    p["qa_complex"] = bool(cplx)
    return out


def stats(err):
    err = np.asarray(err)
    return dict(
        mae=float(np.mean(np.abs(err)) * MH),
        med=float(np.median(np.abs(err)) * MH),
        rms=float(np.sqrt(np.mean(err**2)) * MH),
        mx=float(np.max(np.abs(err)) * MH),
        n=len(err),
    )


def main():
    pts, dropped = load_points()
    mols = sorted({p["mol"] for p in pts})
    train = [p for p in pts if p["mol"] not in HELD]
    held = [p for p in pts if p["mol"] in HELD]
    kappa_fit = fit_kappa(train)
    methods = {}  # name -> array of predictions (aligned with pts)
    for p in pts:
        b = baselines(p, kappa_fit)
        for k, v in b.items():
            methods.setdefault(k, []).append(v)
    for k in methods:
        methods[k] = np.array(methods[k])
    fci = np.array([p["fci"] for p in pts])
    idx_held = np.array([p["mol"] in HELD for p in pts])

    # --- singularity-derived oracles (use the 20-term series: NOT a usable method, an upper bound of the idea)
    orc3 = np.array([rho_oracle(p, 3) for p in pts])
    orc4 = np.array([rho_oracle(p, 4) for p in pts])
    methods["ORACLE rho*(MP3)"] = np.array(
        [
            R.pole_factor(p["E"], r, 3) if np.isfinite(r) else np.nan
            for p, r in zip(pts, orc3)
        ]
    )
    rs = np.array([SingularityModel.target(p) for p in pts])
    methods["series-pole rho (MP3, from 20 orders)"] = np.array(
        [
            R.pole_factor(p["E"], min(r, 0.98), 3) if np.isfinite(r) else np.nan
            for p, r in zip(pts, rs)
        ]
    )

    # --- learned models: fixed split fit on train, applied to held-out
    learned = {}
    for lvl in (3, 4):
        m = PoleModel(lvl).fit(train)
        methods[f"LEARNED pole-removal MP{lvl} (end-to-end)"] = np.where(
            idx_held, 0, 0
        ) + m.predict(pts)
        learned[lvl] = m
        sm = SingularityModel(lvl).fit(train)
        methods[f"LEARNED pole-removal MP{lvl} (two-stage: predicted Re(1/s))"] = (
            sm.predict(pts)
        )
        learned[f"s{lvl}"] = sm

    ablations = {
        "ABL scaled MP2 (global c)": lambda: ScaledMP2(),
        "ABL scaled MP3 (global w, no descriptors)": lambda: PoleModel(3, feats=[]),
        "ABL pole-removal MP3, only E3/E2": lambda: PoleModel(3, feats=[0]),
        "ABL pole-removal MP3, only gap+t2 (no series ratio)": lambda: PoleModel(
            3, feats=[1, 2, 3]
        ),
        "ABL scaled MP4 (global rho, no descriptors)": lambda: PoleModel(4, feats=[]),
    }
    abl_models = {}
    for k, mk in ablations.items():
        m = mk().fit(train)
        abl_models[k] = m
        methods[k] = m.predict(pts)
    ablation_params = {
        k: (float(m.c) if isinstance(m, ScaledMP2) else float(m.th[0]))
        for k, m in abl_models.items()
    }

    # --- leave-one-molecule-out CV (all molecules): out-of-fold predictions
    cv = {f"CV pole-removal MP{lvl}": np.zeros(len(pts)) for lvl in (3, 4)}
    cvk = np.zeros(len(pts))
    cv_two = {f"CV two-stage MP{lvl}": np.zeros(len(pts)) for lvl in (3, 4)}
    for mol in mols:
        tr = [p for p in pts if p["mol"] != mol]
        te_idx = [i for i, p in enumerate(pts) if p["mol"] == mol]
        te = [pts[i] for i in te_idx]
        kf = fit_kappa(tr)
        for lvl in (3, 4):
            cv[f"CV pole-removal MP{lvl}"][te_idx] = PoleModel(lvl).fit(tr).predict(te)
            cv_two[f"CV two-stage MP{lvl}"][te_idx] = (
                SingularityModel(lvl).fit(tr).predict(te)
            )
        cvk[te_idx] = [R.kappa_mp2(p["num"], p["den"], kf) for p in te]
    cv_abl = {"CV " + k: np.zeros(len(pts)) for k in ablations}
    for mol in mols:
        tr = [p for p in pts if p["mol"] != mol]
        te_idx = [i for i, p in enumerate(pts) if p["mol"] == mol]
        for k, mk in ablations.items():
            cv_abl["CV " + k][te_idx] = mk().fit(tr).predict([pts[i] for i in te_idx])
    methods.update(cv_abl)
    methods.update(cv)
    methods.update(cv_two)
    methods["CV kMP2 (k refit per fold)"] = cvk

    # --- tables
    names = list(methods)
    res = dict(
        points=[
            dict(
                name=p["name"],
                mol=p["mol"],
                f=p["f"],
                held=bool(p["mol"] in HELD),
                fci=p["fci"],
                gap=p["gap"],
                t2max=p["t2max"],
                ovl=p["ovl"],
                ndet=p["ndet"],
                rho_series=float(rs[i]),
                rho_oracle3=float(orc3[i]),
                rho_oracle4=float(orc4[i]),
                sing=R.classify(p["sing"]),
                s_mod=p["sing"]["mod"],
                s_arg=p["sing"]["arg"],
                E=[float(x) for x in p["E"][:8]],
                pred={k: float(methods[k][i]) for k in names},
            )
            for i, p in enumerate(pts)
        ],
        dropped=dropped,
        kappa_fit=kappa_fit,
        ablation_params=ablation_params,
        held=sorted(HELD),
        mols=mols,
        theta={
            str(k): [float(x) for x in (m.th if hasattr(m, "th") else m.w)]
            for k, m in learned.items()
        },
        mu={str(k): [float(x) for x in m.mu] for k, m in learned.items()},
        sd={str(k): [float(x) for x in m.sd] for k, m in learned.items()},
    )
    same = np.array([p["E"][3] / p["E"][2] > 0 for p in pts])
    summ = {}
    for sub, mask in (
        ("held-out, E3/E2>0 (same-sign)", idx_held & same),
        ("held-out, E3/E2<0 (oscillating)", idx_held & ~same),
        ("ALL LOMO, E3/E2>0", same),
        ("ALL LOMO, E3/E2<0", ~same),
        ("held-out all", idx_held),
        ("held-out equilibrium", idx_held & ~np.array([p["stretched"] for p in pts])),
        ("held-out stretched", idx_held & np.array([p["stretched"] for p in pts])),
        ("train (in-sample)", ~idx_held),
        ("ALL out-of-fold (LOMO)", np.ones(len(pts), bool)),
    ):
        summ[sub] = {
            k: stats((methods[k] - fci)[mask])
            for k in names
            if np.all(np.isfinite(methods[k][mask]))
        }
        summ[sub]["_n"] = int(mask.sum())
    res["summary"] = summ
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print("dropped:", dropped)
    for sub, d in summ.items():
        print(f"\n== {sub} (n={d['_n']})  MAE/median/RMS/max in mEh")
        for k, v in d.items():
            if k != "_n":
                print(
                    f"  {k:62s} {v['mae']:9.2f} {v['med']:9.2f} {v['rms']:9.2f} {v['mx']:9.2f}"
                )


if __name__ == "__main__":
    main()
