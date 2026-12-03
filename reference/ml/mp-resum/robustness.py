"""(1) ridge sensitivity, (2) 40 random molecule-level splits: ratio of learned-MP3 MAE to MP2.5 MAE,
(3) how well stage 1 predicts the series-derived singularity.  Writes results/robustness.json."""

import sys, os, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import experiment as X
import resum as R

pts, _ = X.load_points()
mols = sorted({p["mol"] for p in pts})
fci = np.array([p["fci"] for p in pts])
mol_of = np.array([p["mol"] for p in pts])
mp25 = np.array([R.mp25(p["E"]) for p in pts])
mp2 = np.array([p["E"][2] for p in pts])
out = {}

# (1) ridge sensitivity on the fixed split
train = [p for p in pts if p["mol"] not in X.HELD]
held = [p for p in pts if p["mol"] in X.HELD]
hf = np.array([p["fci"] for p in held])
h25 = np.array([R.mp25(p["E"]) for p in held])
base = np.mean(np.abs(h25 - hf))
out["ridge"] = {}
for r in (0.01, 0.1, 0.3, 1.0, 3.0, 10.0):
    m = X.PoleModel(3, ridge=r).fit(train)
    e = np.mean(np.abs(m.predict(held) - hf))
    out["ridge"][r] = dict(mae=float(e * 1e3), ratio_vs_mp25=float(e / base))
    print(
        f"ridge {r:6.2f}: held-out MAE {e * 1e3:7.2f} mEh, ratio to MP2.5 {e / base:.2f}",
        flush=True,
    )

# (2) random splits (1/3 of molecules held out)
rng = np.random.default_rng(0)
ratios, ratios_med, ratios_mp3pade = [], [], []
for t in range(40):
    ho = set(rng.choice(mols, size=len(mols) // 3, replace=False))
    tr = [p for p in pts if p["mol"] not in ho]
    te = [p for p in pts if p["mol"] in ho]
    m = X.PoleModel(3).fit(tr)
    ft = np.array([p["fci"] for p in te])
    el = np.abs(m.predict(te) - ft)
    e25 = np.abs(np.array([R.mp25(p["E"]) for p in te]) - ft)
    ratios.append(el.mean() / e25.mean())
    ratios_med.append(np.median(el) / np.median(e25))
out["random_splits"] = dict(
    ratio_mae=[float(x) for x in ratios], ratio_median=[float(x) for x in ratios_med]
)
q = lambda a: np.percentile(a, [10, 50, 90])
print(
    "random 1/3-molecule splits (n=40): MAE ratio learned/MP2.5  p10/p50/p90 =",
    np.round(q(ratios), 2),
    " fraction <= 1/3:",
    np.mean(np.array(ratios) <= 1 / 3),
    "; median-error ratio p10/p50/p90 =",
    np.round(q(ratios_med), 2),
    " fraction <= 1/3:",
    np.mean(np.array(ratios_med) <= 1 / 3),
)

# (3) stage-1: predicted vs series-derived Re(1/s) on held-out
sm = X.SingularityModel(3).fit(train)
ok = [p for p in held if np.isfinite(sm.target(p))]
yt = np.array([sm.target(p) for p in ok])
yp = sm.rho(ok)
r2 = 1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
out["stage1"] = dict(r2=float(r2), mae=float(np.mean(np.abs(yt - yp))), n=len(ok))
print(
    f"stage 1 (Re(1/s) from descriptors), held-out: R2={r2:.2f}, MAE={np.mean(np.abs(yt - yp)):.2f}, n={len(ok)}"
)
# how well does the series-derived Re(1/s) agree with the energy-optimal rho*? (MP3 level)
rs = np.array([sm.target(p) for p in pts])
ro = np.array([X.rho_oracle(p, 3) for p in pts])
m = np.isfinite(rs) & np.isfinite(ro)
out["rho_agreement"] = dict(
    corr=float(np.corrcoef(rs[m], ro[m])[0, 1]),
    n=int(m.sum()),
    median_abs_diff=float(np.median(np.abs(rs[m] - ro[m]))),
)
print(
    "series Re(1/s) vs energy-optimal rho*: corr %.2f, median |diff| %.2f, n=%d"
    % (out["rho_agreement"]["corr"], out["rho_agreement"]["median_abs_diff"], m.sum())
)
json.dump(out, open(os.path.join(X.OUT, "robustness.json"), "w"), indent=1)
