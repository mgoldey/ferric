"""Subspace-projected CCSD along geometry scans.  python experiment.py <scan> [K ...]
scans: h2o_stretch, h2o_bend, h2o_2d, n2_stretch   -> results/<scan>.json
Oracle at every test point: converged CCSD (same integrals, same equations).
"""

import sys, os, json, time
import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "learned-cc")
)
import lcc
from sscc import *
import geoms

CACHE = "/home/user/ferric-ml/ms-subspace-cc/cache"
os.makedirs(CACHE, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)


def ccsd_hist(H, t0, eref, maxit=60, tol=1e-9):
    """lcc.solve algorithm, recording the energy at every residual build (builds to 0.1 mEh)."""
    no, nv = H.no, H.nv
    D1, D2 = denoms(H)
    t1, t2 = t0
    diis = Diis()
    es_ = []
    for it in range(maxit):
        e, R1, R2 = residuals(H, t1, t2, W1)
        es_.append(e)
        res = max(np.abs(R1).max(), np.abs(R2).max())
        if res < tol:
            break
        n1, n2 = t1 + R1 / D1, t2 + R2 / D2
        x = diis.push(
            np.concatenate([n1.ravel(), n2.ravel()]),
            np.concatenate([(n1 - t1).ravel(), (n2 - t2).ravel()]),
        )
        t1 = x[: no * nv].reshape(no, nv)
        t2 = x[no * nv :].reshape(no, no, nv, nv)
    err = np.abs(np.array(es_) - eref)

    def first_below(th):
        for i in range(len(err)):
            if np.all(err[i:] < th):
                return i + 1
        return len(err) + 1

    return dict(
        builds_conv=len(es_), b_1mEh=first_below(1e-3), b_01mEh=first_below(1e-4)
    )


NFC = 1
BASIS = "6-31g"


def get_snapshot(tag, mol):
    f = os.path.join(CACHE, tag + "_fc%d_%s.npz" % (NFC, BASIS))
    P = Problem(mol, bs_name=BASIS, nfc=NFC)
    if os.path.exists(f):
        z = np.load(f)
        return P, (z["t1"], z["t2"]), (z["L1"], z["L2"]), float(z["e"])
    r = solve_ccsd(P.H, tol=1e-10)
    assert r["converged"], tag
    L1, L2, it, res = solve_lambda(P.H, r["t1"], r["t2"], tol=1e-9)
    assert res < 1e-7, (tag, res)
    np.savez(f, t1=r["t1"], t2=r["t2"], L1=L1, L2=L2, e=r["e"])
    return P, (r["t1"], r["t2"]), (L1, L2), r["e"]


def shepard(x, xs, p=2):
    d = np.linalg.norm((xs - x), axis=1)
    if d.min() < 1e-12:
        w = (d < 1e-12).astype(float)
    else:
        w = 1.0 / d**p
    return w / w.sum()


SCANS = {}


def scan_h2o_stretch():
    lo, hi = 0.85, 1.25
    test = np.linspace(lo + 0.0065, hi - 0.0065, 30)[:, None]
    train = lambda K: np.linspace(lo, hi, K)[:, None]
    return "h2o_stretch", (lambda x: geoms.h2o(x[0], 104.52)), test, train, (lo, hi)


def scan_h2o_bend():
    lo, hi = 85.0, 125.0
    test = np.linspace(lo + 0.65, hi - 0.65, 30)[:, None]
    train = lambda K: np.linspace(lo, hi, K)[:, None]
    return "h2o_bend", (lambda x: geoms.h2o(0.9572, x[0])), test, train, (lo, hi)


def scan_n2_stretch():
    lo, hi = 1.00, 1.30
    test = np.linspace(lo + 0.005, hi - 0.005, 30)[:, None]
    train = lambda K: np.linspace(lo, hi, K)[:, None]
    return "n2_stretch", (lambda x: geoms.n2(x[0])), test, train, (lo, hi)


def scan_h2o_wide():
    # beyond the brief's range: out to ~1.9 Re, where CCSD is no longer benign
    lo, hi = 0.80, 1.80
    test = np.linspace(lo + 0.0167, hi - 0.0167, 30)[:, None]
    train = lambda K: np.linspace(lo, hi, K)[:, None]
    return "h2o_wide", (lambda x: geoms.h2o(x[0], 104.52)), test, train, (lo, hi)


def scan_h2o_stretch_ccpvdz():
    lo, hi = 0.85, 1.25
    test = np.linspace(lo + 0.02, hi - 0.02, 10)[:, None]
    train = lambda K: np.linspace(lo, hi, K)[:, None]
    return (
        "h2o_stretch_ccpvdz",
        (lambda x: geoms.h2o(x[0], 104.52)),
        test,
        train,
        (lo, hi),
    )


def scan_h2o_2d():
    r_lo, r_hi, a_lo, a_hi = 0.88, 1.12, 95.0, 115.0
    rs = np.linspace(r_lo + 0.01, r_hi - 0.01, 6)
    As = np.linspace(a_lo + 1.0, a_hi - 1.0, 5)
    test = np.array([[r, a] for r in rs for a in As])
    c, cr, ca = (r_lo + r_hi) / 2, (r_lo, r_hi), (a_lo, a_hi)
    sets = {
        3: [(r_lo, a_lo), (r_hi, a_lo), ((r_lo + r_hi) / 2, a_hi)],
        4: [(r_lo, a_lo), (r_hi, a_lo), (r_lo, a_hi), (r_hi, a_hi)],
        5: [
            (r_lo, a_lo),
            (r_hi, a_lo),
            (r_lo, a_hi),
            (r_hi, a_hi),
            (c, (a_lo + a_hi) / 2),
        ],
        6: [
            (r_lo, a_lo),
            (r_hi, a_lo),
            (r_lo, a_hi),
            (r_hi, a_hi),
            (c, a_lo),
            (c, a_hi),
        ],
        8: [
            (r_lo, a_lo),
            (r_hi, a_lo),
            (r_lo, a_hi),
            (r_hi, a_hi),
            (c, a_lo),
            (c, a_hi),
            (r_lo, (a_lo + a_hi) / 2),
            (r_hi, (a_lo + a_hi) / 2),
        ],
    }
    train = lambda K: np.array(sets[K])
    return "h2o_2d", (lambda x: geoms.h2o(x[0], x[1])), test, train, None


SCANS = dict(
    h2o_stretch_ccpvdz=scan_h2o_stretch_ccpvdz,
    h2o_wide=scan_h2o_wide,
    h2o_stretch=scan_h2o_stretch,
    h2o_bend=scan_h2o_bend,
    h2o_2d=scan_h2o_2d,
    n2_stretch=scan_n2_stretch,
)


def run(scan, Ks, align="polar"):
    global NFC, BASIS
    NFC = 2 if scan.startswith("n2") else 1
    BASIS = "cc-pvdz" if scan.endswith("ccpvdz") else "6-31g"
    name, builder, test, train, _ = SCANS[scan]()
    scale = test.max(0) - test.min(0)
    out = dict(scan=scan, test=test.tolist(), K={}, align=align)
    # test-point problems and oracles (shared across K)
    t0 = time.time()
    tp = []
    for i, x in enumerate(test):
        P = Problem(builder(x), bs_name=BASIS, nfc=NFC)
        r = solve_ccsd(P.H, tol=1e-10)
        assert r["converged"], (scan, x)
        tp.append((P, r))
    print("oracles done %.1fs" % (time.time() - t0), flush=True)
    for K in Ks:
        xs = train(K)
        snaps = [
            get_snapshot(
                "%s_%d_%d_%s" % (scan, K, k, "_".join("%.4f" % v for v in x)),
                builder(x),
            )
            for k, x in enumerate(xs)
        ]
        recs = []
        Jprev = None
        for i, x in enumerate(test):
            P, ref = tp[i]
            eref = ref["e"]
            Ts, Ls = [], []
            for Ps, T, L, _e in snaps:
                if align == "polar":
                    Wo, Wv = procrustes_rotations(Ps, P)
                elif align == "loc":
                    Wo, Wv = localized_rotations(Ps, P)
                elif (
                    align == "sign"
                ):  # sign-only alignment of canonical orbitals (no rotation)
                    M = Ps.C.T @ P.S @ P.C
                    Wo = np.diag(np.sign(np.diag(M)[: P.nocc]))
                    Wv = np.diag(np.sign(np.diag(M)[P.nocc :]))
                else:  # none
                    Wo, Wv = identity_rot(P)
                Ts.append(transport(T, Wo, Wv))
                Ls.append(transport(L, Wo, Wv))
            sh = shepard(x / scale, xs / scale)
            c0 = cardinal(x, xs)
            rec = dict(x=x.tolist(), eref=eref)
            ev = lambda c: residuals(P.H, *combine(c, Ts), W1)[0] - eref
            rec["err_shepard"] = ev(sh)  # interpolation of amplitudes, 0 Galerkin work
            rec["err_c0"] = ev(c0)
            kn = int(np.argmax(sh))
            rec["err_nearest"] = residuals(P.H, Ts[kn][0], Ts[kn][1], W1)[0] - eref

            def b_to(
                tr, th
            ):  # builds until the accepted energy is within th of the oracle
                for nb, e in tr:
                    if abs(e - eref) < th:
                        return nb
                return None

            # (b) Lambda-Galerkin, FD-Jacobian Newton (K extra builds per Newton step)
            g = galerkin(P.H, Ts, Ls, c0, tol=1e-8)
            rec.update(
                err_gal=g["e"] - eref,
                builds_gal=g["builds"],
                b01_gal=b_to(g["trace"], 1e-4),
                b1_gal=b_to(g["trace"], 1e-3),
                gal_conv=bool(np.abs(g["F"]).max() < 1e-7),
                c=g["c"].tolist(),
                c0=c0.tolist(),
            )
            # (b') Broyden with the Jacobian carried over from the previous scan point
            if Jprev is None:
                Jprev = fd_jac(
                    P.H, Ts, Ls, c0
                )  # first point only; not counted against the scan
            gb = galerkin(P.H, Ts, Ls, c0, tol=1e-8, jac0=Jprev, broyden=True)
            Jprev = gb["Jlast"]
            rec.update(
                err_bro=gb["e"] - eref,
                builds_bro=gb["builds"],
                b01_bro=b_to(gb["trace"], 1e-4),
                b1_bro=b_to(gb["trace"], 1e-3),
                bro_conv=bool(np.abs(gb["F"]).max() < 1e-7),
            )
            # (c) ablation: amplitude-projected Galerkin <T_j|R> = 0 (no Lambda)
            ga = galerkin(P.H, Ts, Ls, c0, tol=1e-8, mode="amp")
            rec.update(
                err_amp=ga["e"] - eref,
                amp_conv=bool(np.abs(ga["F"]).max() < 1e-7),
                b01_amp=b_to(ga["trace"], 1e-4),
            )
            # (d) baselines: conventional CCSD (DIIS) from the nearest transported snapshot / MP2
            rec["ccsd_from_nearest"] = ccsd_hist(P.H, Ts[kn], eref)
            z1 = np.zeros_like(Ts[0][0])
            z2 = np.zeros_like(Ts[0][1])
            rec["ccsd_from_mp2"] = ccsd_hist(
                P.H, (z1, residuals(P.H, z1, z2, W1)[2] / denoms(P.H)[1]), eref
            )
            # (e) certificates at the converged Galerkin solution
            Lx1, Lx2, _, _ = solve_lambda(P.H, ref["t1"], ref["t2"], tol=1e-9)
            D1, D2 = denoms(P.H)

            def certs(gs):
                T1s, T2s = gs["t"]
                R1s, R2s = gs["R"]
                out_ = dict(truth=eref - gs["e"], exactL=pair(Lx1, Lx2, R1s, R2s))
                for nm, cw in (("c0", c0), ("cstar", gs["c"])):
                    Lc = combine(cw, Ls)
                    _, g1, g2, _, _ = lagr_grad(P.H, T1s, T2s, Lc[0], Lc[1])
                    out_["cheap_" + nm] = pair(
                        Lc[0] + g1 / D1, Lc[1] + g2 / D2, R1s, R2s
                    )
                out_["rmax"] = float(max(np.abs(R1s).max(), np.abs(R2s).max()))
                return out_

            rec["cert"] = certs(g)
            # loosely stopped production-style iterate: |F|max < 1e-5
            gl = galerkin(P.H, Ts, Ls, c0, tol=1e-5, jac0=Jprev, broyden=True)
            rec["loose"] = dict(builds=gl["builds"], err=gl["e"] - eref, cert=certs(gl))
            recs.append(rec)
        out["K"][str(K)] = recs
        m = lambda k: 1e3 * max(abs(r[k]) for r in recs)
        mean = lambda f: np.mean([f(r) for r in recs])
        print(
            "K=%d max|err| mEh: c0 %.4f gal %.5f bro %.5f amp %.5f nearest %.3f shepard %.3f | builds: gal %.1f bro %.1f loose %.1f; to 0.1 mEh gal %.1f bro %.1f | CCSD to 0.1 mEh: nearest %.1f mp2 %.1f; conv %.1f"
            % (
                K,
                m("err_c0"),
                m("err_gal"),
                m("err_bro"),
                m("err_amp"),
                m("err_nearest"),
                m("err_shepard"),
                mean(lambda r: r["builds_gal"]),
                mean(lambda r: r["builds_bro"]),
                mean(lambda r: r["loose"]["builds"]),
                mean(lambda r: r["b01_gal"] or 99),
                mean(lambda r: r["b01_bro"] or 99),
                mean(lambda r: r["ccsd_from_nearest"]["b_01mEh"]),
                mean(lambda r: r["ccsd_from_mp2"]["b_01mEh"]),
                mean(lambda r: r["ccsd_from_mp2"]["builds_conv"]),
            ),
            flush=True,
        )
        json.dump(
            out,
            open(
                os.path.join(
                    HERE,
                    "results",
                    "%s%s.json" % (scan, "" if align == "polar" else "_" + align),
                ),
                "w",
            ),
        )
    return out


def fd_jac(H, Ts, Ls, c, fd=1e-5):
    K = len(Ts)

    def Fv(c):
        t1, t2 = combine(c, Ts)
        e, R1, R2 = residuals(H, t1, t2, W1)
        return np.array([pair(p[0], p[1], R1, R2) for p in Ls])

    F0 = Fv(c)
    J = np.empty((K, K))
    for k in range(K):
        ck = c.copy()
        ck[k] += fd
        J[:, k] = (Fv(ck) - F0) / fd
    return J


if __name__ == "__main__":
    scan = sys.argv[1]
    Ks = [int(a) for a in sys.argv[2:] if a.isdigit()] or [3, 4, 5, 6]
    align = "polar"
    for a in sys.argv[2:]:
        if a in ("sign", "none", "loc"):
            align = a
    run(scan, Ks, align)
