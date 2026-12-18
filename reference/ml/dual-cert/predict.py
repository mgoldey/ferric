"""Held-out prediction of the dual along a 1-D geometry path (cached canonical labels).
Regressors: GP/kernel-ridge (RBF, length scale picked by inner leave-one-out error in Y space),
Chebyshev polynomial (degree 3..5).  Training sets: every other point removed one at a time (LOO),
and sparse equispaced training sets of k points tested on everything else.
Every predicted Y is PSD-projected, so each printed bound is certified.
usage: predict.py SYSTEM [--polish N]"""

import sys, json, numpy as np
import dualcert as dc, systems as S, opt
from transfer import load, metrics


def vec(d):
    return np.concatenate([d["YQ"].ravel(), d["YG"].ravel()])


def unvec(sp, v):
    return v[: sp.ng**2].reshape(sp.ng, sp.ng), v[sp.ng**2 :].reshape(sp.n**2, sp.n**2)


def gp_fit_predict(xtr, Ytr, xs, ell, lam=1e-10):
    xtr = np.asarray(xtr)
    xs = np.atleast_1d(xs)
    k = lambda a, b: np.exp(-0.5 * ((a[:, None] - b[None, :]) / ell) ** 2)
    mu = Ytr.mean(0)
    W = np.linalg.solve(k(xtr, xtr) + lam * np.eye(len(xtr)), k(xtr, xs))
    return mu + W.T @ (Ytr - mu)


def pick_ell(xtr, Ytr, cands):
    best = None
    for ell in cands:
        err = 0.0
        for i in range(len(xtr)):
            m = np.arange(len(xtr)) != i
            p = gp_fit_predict(np.array(xtr)[m], Ytr[m], np.array([xtr[i]]), ell)[0]
            err += np.linalg.norm(p - Ytr[i]) ** 2
        if best is None or err < best[0]:
            best = (err, ell)
    return best[1]


def poly_predict(xtr, Ytr, xs, deg):
    xtr = np.asarray(xtr)
    deg = min(deg, len(xtr) - 1)
    lo, hi = xtr.min(), xtr.max()
    sc = lambda x: 2 * (np.asarray(x) - lo) / (hi - lo) - 1
    A = np.polynomial.chebyshev.chebvander(sc(xtr), deg)
    coef, *_ = np.linalg.lstsq(A, Ytr, rcond=None)
    return np.polynomial.chebyshev.chebvander(sc(np.atleast_1d(xs)), deg) @ coef


def main():
    name = sys.argv[1]
    npol = (
        int(sys.argv[sys.argv.index("--polish") + 1]) if "--polish" in sys.argv else 5
    )
    L = load(name)
    xs = sorted(L)
    step = float(np.median(np.diff(xs)))
    probs = {
        x: S.problem(S.system(name, x, with_rdm=False, frame="lowdin")) for x in xs
    }
    sp = probs[xs[0]].sp
    V = {x: vec(L[x]) for x in xs}
    rows = []

    def evaluate(kind, tag, xb, v):
        YQ, YG = dc.psd_project(sp, *unvec(sp, v))
        b = dc.bound(probs[xb], YQ, YG)
        m = metrics(L[xb], b)
        m.update(kind=kind, tag=tag, xb=xb)
        _, _, bp, _ = opt.polish(probs[xb], YQ, YG, steps=npol)
        _, _, bp3, _ = opt.polish(probs[xb], YQ, YG, steps=3 * npol)
        m["polish"] = metrics(L[xb], bp)["loss_mEh"]
        m["polish3x"] = metrics(L[xb], bp3)["loss_mEh"]
        rows.append(m)

    # ---- LOO over interior points, all other points train
    for i in range(1, len(xs) - 1):
        xb = xs[i]
        tr = [x for x in xs if x != xb]
        Ytr = np.array([V[x] for x in tr])
        ell = pick_ell(tr, Ytr, [3 * step, 5 * step, 8 * step, 12 * step])
        evaluate(
            "loo-gp", f"ell={ell / step:.0f}h", xb, gp_fit_predict(tr, Ytr, xb, ell)[0]
        )
        for deg in (3, 4, 5):
            evaluate(f"loo-poly{deg}", "", xb, poly_predict(tr, Ytr, xb, deg)[0])
    # ---- sparse training sets: k equispaced points, test on all the others
    for k in (4, 6, 9):
        if k > len(xs):
            continue
        idx = np.unique(np.round(np.linspace(0, len(xs) - 1, k)).astype(int))
        tr = [xs[j] for j in idx]
        Ytr = np.array([V[x] for x in tr])
        ell = pick_ell(
            tr,
            Ytr,
            [0.5 * (tr[-1] - tr[0]), 1.0 * (tr[-1] - tr[0]), 2 * (tr[-1] - tr[0])],
        )
        for xb in xs:
            if xb in tr or not (tr[0] < xb < tr[-1]):
                continue
            evaluate(f"sparse{k}-gp", "", xb, gp_fit_predict(tr, Ytr, xb, ell)[0])
            evaluate(f"sparse{k}-poly", "", xb, poly_predict(tr, Ytr, xb, k - 1)[0])
    json.dump(
        rows,
        open(f"/home/user/ferric-ml/ms-dual-cert/labels/predict_{name}.json", "w"),
        indent=1,
    )
    kinds = sorted({r["kind"] for r in rows})
    print(
        f"{name}: held-out prediction (loss = E_DQG - bound, mEh; GO needs loss <= 0.2*gap + 1 mEh; polish = {npol}/{3 * npol} L-BFGS iterations)"
    )
    for k in kinds:
        sel = [r for r in rows if r["kind"] == k]
        loss = np.array([r["loss_mEh"] for r in sel])
        gap = np.array([r["gap_mEh"] for r in sel])
        rec = np.array([r["recovered"] for r in sel])
        p = np.array([r["polish"] for r in sel])
        p3 = np.array([r["polish3x"] for r in sel])
        print(
            f"{k:>14s} n={len(sel):3d} loss median {np.median(loss):8.3f} max {loss.max():8.3f} | median gap {np.median(gap):5.2f} | GO-frac {np.mean([r['go'] for r in sel]):.2f} | P->DQG rec. min {rec.min():.4f} | polish{npol} med {np.median(p):.3f} max {p.max():.3f} | polish{3 * npol} med {np.median(p3):.3f} max {p3.max():.3f}"
        )
    print("max violation (bound - E_FCI) [Eh]:", max(r["viol"] for r in rows))


if __name__ == "__main__":
    main()
