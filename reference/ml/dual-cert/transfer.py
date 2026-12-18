"""Transfer / prediction experiments on cached reference labels.
usage: transfer.py SYSTEM  [--polish N]
Everything printed is a certified bound at the target geometry (dualcert.bound of a PSD-projected Y)."""

import os, sys, glob, json, time, numpy as np
import dualcert as dc, systems as S, opt
from gen_labels import OUT, label

MEH = 1e3


def load(name, frame="lowdin"):
    out = {}
    for f in sorted(glob.glob(f"{OUT}/{name}_{frame}_*.npz")):
        d = dict(np.load(f))
        out[round(float(d["x"]), 4)] = d
        if (
            os.environ.get("CANON", "1") == "1"
        ):  # swap the solver's arbitrary dual for the canonical one
            g = np.load(f.replace(f"{name}_{frame}_", f"canon_{name}_"))
            d["YQ_raw"], d["YG_raw"] = d["YQ"], d["YG"]
            d["YQ"], d["YG"] = g["YQ"], g["YG"]
    return out


def metrics(d, b):
    """loss to the DQG optimum (mEh), fraction of the DQG gap lost, GO flag, P->DQG recovery."""
    gap = d["e_fci"] - d["e_dqg"]
    loss = d["e_dqg"] - b
    return dict(
        bound=float(b),
        loss_mEh=MEH * loss,
        gap_mEh=MEH * gap,
        frac_gap_lost=loss / gap if gap > 0 else np.nan,
        go=bool(loss <= 0.2 * gap + 1e-3),
        recovered=(b - d["e_p"]) / (d["e_dqg"] - d["e_p"]),
        viol=float(b - d["e_fci"]),
    )


def kernel_predict(xs_tr, Y_tr, x, ell, lam=1e-8):
    xs_tr = np.asarray(xs_tr)
    k = lambda a, b: np.exp(-0.5 * ((a[:, None] - b[None, :]) / ell) ** 2)
    K = k(xs_tr, xs_tr) + lam * np.eye(len(xs_tr))
    w = np.linalg.solve(K, k(xs_tr, np.array([x])))[:, 0]
    return w @ Y_tr, w


def main():
    name = sys.argv[1]
    npol = (
        int(sys.argv[sys.argv.index("--polish") + 1]) if "--polish" in sys.argv else 5
    )
    L = load(name)
    xs = sorted(L)
    print(f"{name}: {len(xs)} geometries {xs[0]}..{xs[-1]}")
    probs = {
        x: S.problem(S.system(name, x, with_rdm=False, frame="lowdin")) for x in xs
    }
    sp = probs[xs[0]].sp
    rows = []
    # ---- (b) one-shot transfer from a neighbour at |dR| in (0.05, 0.1, 0.2) ----
    for dR in (0.05, 0.1, 0.2):
        for xb in xs:
            for sgn in (-1, 1):
                xa = round(xb + sgn * dR, 4)
                if xa not in L:
                    continue
                YQ, YG = dc.psd_project(sp, L[xa]["YQ"], L[xa]["YG"])
                b0 = dc.bound(probs[xb], YQ, YG)
                m = metrics(L[xb], b0)
                m.update(kind="transfer", dR=dR, xb=xb, xa=xa)
                YQp, YGp, bp, nit = opt.polish(probs[xb], YQ, YG, steps=npol)
                mp = metrics(L[xb], bp)
                m["polish"] = mp["loss_mEh"]
                YQp, YGp, bp2, _ = opt.polish(probs[xb], YQ, YG, steps=3 * npol)
                m["polish3x"] = metrics(L[xb], bp2)["loss_mEh"]
                rows.append(m)
    # ---- (c) held-out interior prediction ----
    step = np.median(np.diff(xs))
    for i in range(1, len(xs) - 1):
        xb = xs[i]
        tr = [x for x in xs if x != xb]
        Ytr = np.array(
            [np.concatenate([L[x]["YQ"].ravel(), L[x]["YG"].ravel()]) for x in tr]
        )
        for ell_mult in (2.0, 4.0):
            yv, w = kernel_predict(tr, Ytr, xb, ell_mult * step)
            YQ = yv[: sp.ng**2].reshape(sp.ng, sp.ng)
            YG = yv[sp.ng**2 :].reshape(sp.n**2, sp.n**2)
            YQ, YG = dc.psd_project(sp, YQ, YG)
            b0 = dc.bound(probs[xb], YQ, YG)
            m = metrics(L[xb], b0)
            m.update(kind=f"gp{ell_mult:g}", xb=xb)
            rows.append(m)
        # linear interpolation of the two neighbours
        xa, xc = xs[i - 1], xs[i + 1]
        t = (xb - xa) / (xc - xa)
        YQ = (1 - t) * L[xa]["YQ"] + t * L[xc]["YQ"]
        YG = (1 - t) * L[xa]["YG"] + t * L[xc]["YG"]
        b0 = dc.bound(probs[xb], YQ, YG)  # convex combination of PSD is PSD
        m = metrics(L[xb], b0)
        m.update(kind="interp", xb=xb)
        rows.append(m)
    json.dump(rows, open(f"{OUT}/transfer_{name}.json", "w"), indent=1)
    # ---- summary ----
    import collections

    def summ(sel, label):
        if not sel:
            return
        loss = np.array([r["loss_mEh"] for r in sel])
        gap = np.array([r["gap_mEh"] for r in sel])
        rec = np.array([r["recovered"] for r in sel])
        go = np.mean([r["go"] for r in sel])
        s = (
            f"{label:>22s}  n={len(sel):3d}  loss mEh median {np.median(loss):8.3f} max {loss.max():8.3f}  gap(DQG) median {np.median(gap):6.2f}  "
            f"loss/gap median {np.median(loss / gap):6.2f}  P->DQG recovered min {rec.min():.4f}  GO-frac {go:.2f}"
        )
        if sel[0].get("polish") is not None and "polish" in sel[0]:
            pl = np.array([r["polish"] for r in sel])
            p3 = np.array([r["polish3x"] for r in sel])
            s += f"  | polish{npol}: median {np.median(pl):.3f} max {pl.max():.3f}; polish{3 * npol}: median {np.median(p3):.3f} max {p3.max():.3f}"
        print(s)

    for dR in (0.05, 0.1, 0.2):
        summ(
            [r for r in rows if r["kind"] == "transfer" and r["dR"] == dR],
            f"transfer dR={dR}",
        )
    for k in ("interp", "gp2", "gp4"):
        summ([r for r in rows if r["kind"] == k], k + " held-out")
    print(
        "max violation (bound - E_FCI) over all evaluated bounds [Eh]:",
        max(r["viol"] for r in rows),
    )


if __name__ == "__main__":
    main()
