"""How many eigenproblem evaluations does the dual need to get within 1 / 0.2 mEh of the DQG optimum,
from a predicted Y (GP, length 4 grid steps, held-out geometry) versus a cold start?  The count is of
objective+gradient evaluations (one eigendecomposition per Sz block each); bound re-evaluated exactly
(mu=0) at every evaluation.  usage: warmstart.py SYSTEM [ntest]"""

import sys, numpy as np
from scipy.optimize import minimize
import dualcert as dc, systems as S, opt
from transfer import load
from predict import vec, unvec, gp_fit_predict


def run(prob, YQ0, YG0, e_dqg, mus, maxiter=400):
    sp = prob.sp
    x = opt.pack_L(sp, YQ0, YG0)
    nev = [0]
    best = [-np.inf]
    log = []
    for mu in mus:

        def fun(x):
            YQ, YG, Ls = opt.unpack_L(sp, x)
            val, gQ, gG = opt.smooth_value_grad(prob, YQ, YG, mu)
            nev[0] += 1
            b = dc.bound(prob, YQ, YG)  # exact (mu=0) bound, certified
            best[0] = max(best[0], b)
            log.append((nev[0], best[0]))
            g = [
                (2 * ((gQ if k == "Q" else gG)[np.ix_(i, i)]) @ L).ravel()
                for (k, i), L in zip(opt.blocks(sp), Ls)
            ]
            return -val, -np.concatenate(g)

        r = minimize(
            fun,
            x,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=maxiter, maxcor=30),
        )
        x = r.x
    return log


def first_within(log, e_dqg, tol):
    for n, b in log:
        if e_dqg - b <= tol:
            return n
    return None


def main():
    name = sys.argv[1]
    ntest = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    L = load(name)
    xs = sorted(L)
    step = float(np.median(np.diff(xs)))
    interior = xs[1:-1]
    pick = [
        interior[i]
        for i in np.linspace(0, len(interior) - 1, min(ntest, len(interior))).astype(
            int
        )
    ]
    for xb in pick:
        prob = S.problem(S.system(name, xb, with_rdm=False, frame="lowdin"))
        sp = prob.sp
        tr = [x for x in xs if x != xb]
        Ytr = np.array([vec(L[x]) for x in tr])
        YQ, YG = dc.psd_project(
            sp, *unvec(sp, gp_fit_predict(tr, Ytr, xb, 4 * step)[0])
        )
        e = L[xb]["e_dqg"]
        warm = run(prob, YQ, YG, e, (3e-4, 1e-4, 3e-5))
        ini = 1e-3
        cQ = np.where(dc.block_mask_Q(sp), ini * np.eye(sp.ng), 0)
        cG = np.where(dc.block_mask_G(sp), ini * np.eye(sp.n**2), 0)
        cold = run(prob, cQ, cG, e, (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5))
        f = lambda l, t: first_within(l, e, t)
        print(
            f"{name} x={xb}: start bound loss {1e3 * (e - warm[0][1]):.2f} mEh; evaluations to within 1 mEh / 0.2 mEh of E_DQG:"
            f" warm {f(warm, 1e-3)} / {f(warm, 2e-4)} ; cold {f(cold, 1e-3)} / {f(cold, 2e-4)} ; (warm end {1e3 * (e - warm[-1][1]):.3f}, cold end {1e3 * (e - cold[-1][1]):.3f} mEh after {warm[-1][0]} / {cold[-1][0]} evals)",
            flush=True,
        )


if __name__ == "__main__":
    main()
