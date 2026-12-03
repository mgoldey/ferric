"""Alchemical N2 -> CO subspace CCSD.  python alch_experiment.py  -> results/alch.json
nuclear charges (7-l, 7+l), N 6-31G basis on both centres, R = 1.12 A, frozen 1s cores.
interp: snapshots at l = linspace(0,1,K), 30 test points in (0,1)
extrap: snapshots at l = linspace(0,0.75,K), 30 test points in (0.75,1.0], the last one is CO.
"""

import sys, os, json, time
import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "learned-cc")
)
import lcc
from sscc import *
from alch import AlchProblem, nuc_parts

HERE = os.path.dirname(os.path.abspath(__file__))
parts = nuc_parts(1.12)
out = {}
for mode, Ks in (("interp", [3, 4, 5]), ("extrap", [3, 4, 5, 6])):
    if mode == "interp":
        test = np.linspace(0.0167, 0.9833, 30)
        train = lambda K: np.linspace(0, 1, K)
    else:
        test = np.linspace(0.75 + 0.25 / 30, 1.0, 30)
        train = lambda K: np.linspace(0, 0.75, K)
    tp = []
    for lam in test:
        P = AlchProblem(parts, lam)
        r = solve_ccsd(P.H, tol=1e-10)
        assert r["converged"], lam
        tp.append((P, r))
    out[mode] = dict(test=test.tolist(), K={})
    for K in Ks:
        xs = train(K)
        snaps = []
        for lam in xs:
            P = AlchProblem(parts, lam)
            r = solve_ccsd(P.H, tol=1e-10)
            L1, L2, it, res = solve_lambda(P.H, r["t1"], r["t2"])
            assert res < 1e-7
            snaps.append((P, (r["t1"], r["t2"]), (L1, L2)))
        recs, Jprev = [], None
        for i, lam in enumerate(test):
            P, ref = tp[i]
            eref = ref["e"]
            Ts, Ls = [], []
            for Ps, T, L in snaps:
                Wo, Wv = procrustes_rotations(Ps, P)
                Ts.append(transport(T, Wo, Wv))
                Ls.append(transport(L, Wo, Wv))
            c0 = cardinal(np.array([lam]), xs[:, None])
            ev = lambda c: residuals(P.H, *combine(c, Ts), W1)[0] - eref
            rec = dict(x=float(lam), eref=eref, err_c0=ev(c0))
            kn = int(np.argmin(abs(xs - lam)))
            rec["err_nearest"] = residuals(P.H, Ts[kn][0], Ts[kn][1], W1)[0] - eref
            g = galerkin(P.H, Ts, Ls, c0, tol=1e-8)
            rec.update(
                err_gal=g["e"] - eref,
                builds_gal=g["builds"],
                conv=bool(np.abs(g["F"]).max() < 1e-7),
            )
            ga = galerkin(P.H, Ts, Ls, c0, tol=1e-8, mode="amp")
            rec.update(
                err_amp=ga["e"] - eref, amp_conv=bool(np.abs(ga["F"]).max() < 1e-7)
            )
            Lx1, Lx2, _, _ = solve_lambda(P.H, ref["t1"], ref["t2"])
            R1s, R2s = g["R"]
            rec["cert_exactL"] = pair(Lx1, Lx2, R1s, R2s)
            D1, D2 = denoms(P.H)
            Lc = combine(g["c"], Ls)
            _, g1, g2, _, _ = lagr_grad(P.H, *g["t"], Lc[0], Lc[1])
            rec["cert_cheap"] = pair(Lc[0] + g1 / D1, Lc[1] + g2 / D2, R1s, R2s)
            rec["truth"] = eref - g["e"]
            recs.append(rec)
        out[mode]["K"][str(K)] = recs
        m = lambda k: 1e3 * max(abs(r[k]) for r in recs)
        print(
            mode,
            "K=%d max|err| mEh: c0 %.4f gal %.4f amp %.4f nearest %.3f; last pt err_gal %.4f; Ecorr range %.1f..%.1f mEh; builds %.1f; conv %d/30"
            % (
                K,
                m("err_c0"),
                m("err_gal"),
                m("err_amp"),
                m("err_nearest"),
                1e3 * recs[-1]["err_gal"],
                -1e3 * recs[0]["eref"],
                -1e3 * recs[-1]["eref"],
                np.mean([r["builds_gal"] for r in recs]),
                sum(r["conv"] for r in recs),
            ),
            flush=True,
        )
        json.dump(out, open(os.path.join(HERE, "results", "alch.json"), "w"))
