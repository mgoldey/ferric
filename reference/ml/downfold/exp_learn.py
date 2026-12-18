"""Ridge-learn the dressing dH(r,theta) of C2v H2O in the local basis; held-out geometries.
usage: exp_learn.py K"""

import sys, glob, os, json, numpy as np
import lib, local

K = int(sys.argv[1]) if len(sys.argv) > 1 else 2
D = f"/home/user/ferric-ml/ms-downfold/data_k{K}"


def load(prefix):
    return {
        os.path.basename(f)[:-4]: dict(np.load(f))
        for f in sorted(glob.glob(f"{D}/{prefix}*.npz"))
    }


tr, te, ex = load("tr"), load("te"), load("ex")


def feat(d, deg):
    x = (d["r"] - 0.97) / 0.1
    y = (d["th"] - 105) / 6.0
    cols = [1, x, y] + ([x * x, x * y, y * y] if deg == 2 else [])
    return np.array(cols)


def dH(d):
    return np.concatenate(
        [
            [d["c_eff"] - d["c_bare"]],
            (d["h_eff"] - d["h_bare"]).ravel(),
            (d["G_eff"] - d["G_bare"]).ravel(),
        ]
    )


def unpack(vec, n):
    return (
        vec[0],
        vec[1 : 1 + n * n].reshape(n, n),
        vec[1 + n * n :].reshape(n, n, n, n),
    )


def energy(d, c, h, G, nel=10):
    n = h.shape[0]
    hs, v = local.spin_expand(h, G)
    Q, _ = np.linalg.qr(np.hstack([d["Cocc"], np.eye(2 * n)]))
    # first nel columns span the occupied guess
    E, e0 = local.solve_plain(c, hs, v, nel, C0=Q)
    return E


def run(deg, alpha, drop=None):
    X = np.array([feat(d, deg) for d in tr.values()])
    Y = np.array([dH(d) for d in tr.values()])
    W = np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ Y)
    res = {}
    for grp, ds in (("held-out", te), ("extrap", ex)):
        for name, d in ds.items():
            n = d["h_bare"].shape[0]
            true = dH(d)
            pred = feat(d, deg) @ W
            if drop == "v":
                pred[1 + n * n :] = 0
                true_use = true
            c, h, G = unpack(pred, n)
            Ep = energy(d, d["c_bare"] + c, d["h_bare"] + h, d["G_bare"] + G)
            ct, ht, Gt = unpack(true, n)
            Et = energy(d, d["c_bare"] + ct, d["h_bare"] + ht, d["G_bare"] + Gt)
            Eb = energy(d, d["c_bare"], d["h_bare"], d["G_bare"])
            res[name] = dict(
                group=grp,
                r=float(d["r"]),
                th=float(d["th"]),
                err_vs_trueHeff=1e3 * (Ep - Et),
                err_vs_fullCCSD=1e3 * (Ep - float(d["Ef"])),
                true_vs_full=1e3 * (Et - float(d["Ef"])),
                bare_vs_full=1e3 * (Eb - float(d["Ef"])),
                dH_rel_err=float(np.linalg.norm(pred - true) / np.linalg.norm(true)),
            )
    return res


allres = {}
for deg, alpha in [(1, 1e-6), (2, 1e-6), (2, 1e-3)]:
    r = run(deg, alpha)
    allres[f"deg{deg}_a{alpha}"] = r
    print(f"== features degree {deg}, ridge alpha {alpha}, {len(tr)} train geometries")
    for n_, x in r.items():
        print(
            f" {n_} ({x['group']}, r={x['r']}, th={x['th']}): learned-vs-true H_eff {x['err_vs_trueHeff']:+.3f} mEh | learned vs full CCSD {x['err_vs_fullCCSD']:+.3f} | true H_eff vs full {x['true_vs_full']:+.3f} | bare P vs full {x['bare_vs_full']:+.1f} | dH rel err {x['dH_rel_err']:.3f}"
        )
json.dump(allres, open(f"results_learn_k{K}.json", "w"), indent=1)
